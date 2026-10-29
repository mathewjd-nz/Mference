import Foundation

/// Read-only capture of the DeepSeek-V4 decode router for matter-stream
/// research: one line per (token position, layer) carrying the ranked top-k
/// expert ids, their routing weights, which ids were resident versus demanded,
/// and the scout (PILOT) prediction for the next layer.
///
/// Enabled only by `MFERENCE_TRACE_EXPERTS=<path>`; `nil` otherwise, so a
/// production decode allocates nothing, opens no file and behaves identically.
/// It reads buffers the decode loop has already produced and never feeds the
/// model, so every prefetch mode stays byte-identical with it on.
///
/// Columns (tab-separated):
///   position  token  layer  ids  weights  hits  misses  pred_next  pred_next_w
/// `ids`/`pred_next` are comma-separated expert ids; `weights`/`pred_next_w`
/// are the matching gate weights. `misses` are the 0-based **rank positions**
/// (0..<topK, in `ids`/`weights` order) whose expert was not resident and so
/// demanded an SSD read; `hits` is the count that were resident.
/// `@unchecked Sendable`: every access to `handle`/`lock` is serialized by
/// `lock`, and the class holds no other mutable state.
final class ExpertTraceLogger: @unchecked Sendable {
    static let shared: ExpertTraceLogger? = ExpertTraceLogger.make()

    private static func make() -> ExpertTraceLogger? {
        guard let raw = ProcessInfo.processInfo.environment["MFERENCE_TRACE_EXPERTS"],
              !raw.isEmpty else { return nil }
        let path = (raw as NSString).expandingTildeInPath
        return ExpertTraceLogger(path: path)
    }

    private let handle: FileHandle
    private let lock = NSLock()

    private init?(path: String) {
        FileManager.default.createFile(atPath: path, contents: nil)
        guard let handle = try? FileHandle(forWritingTo: URL(fileURLWithPath: path))
        else { return nil }
        self.handle = handle
        append("# mference expert trace v1\n")
    }

    /// One decode layer. `experts` is rank-ordered (descending router score),
    /// `weights` matches it, `misses` are the 0-based rank positions that were
    /// not resident and so demanded an SSD read, and `predicted` is the scout's
    /// guess at the *next* layer's set (empty when no prediction exists).
    func record(position: Int, token: Int32, layer: Int,
                experts: [Int], weights: [Float],
                misses: [Int], predicted: [Int], predWeights: [Float]) {
        let ids = experts.map(String.init).joined(separator: ",")
        let ws = weights.map { String(format: "%.5f", $0) }.joined(separator: ",")
        let ms = misses.map(String.init).joined(separator: ",")
        let ps = predicted.map(String.init).joined(separator: ",")
        let pw = predWeights.map { String(format: "%.5f", $0) }.joined(separator: ",")
        let hits = experts.count - misses.count
        append("\(position)\t\(token)\t\(layer)\t\(ids)\t\(ws)\t\(hits)\t\(ms)\t\(ps)\t\(pw)\n")
    }

    /// Flush and close; call from a decode reset so a capture is complete even
    /// when the process exits without releasing the singleton.
    func close() {
        lock.lock()
        defer { lock.unlock() }
        try? handle.synchronize()
        try? handle.close()
    }

    private func append(_ line: String) {
        guard let data = line.data(using: .utf8) else { return }
        lock.lock()
        defer { lock.unlock() }
        handle.write(data)
    }
}
