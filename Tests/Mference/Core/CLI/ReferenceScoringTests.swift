import Foundation
import Testing
@testable import MferenceCLICore

@Suite struct ReferenceScoringTests {
    @Test func logSoftmaxScoresGoldArgmaxAndTopK() {
        let logits: [Float] = [1, 2, 3, 0, 3]
        let score = ReferenceScoring.score(logits: logits, gold: 1, softcap: 0, topK: 3)
        let lse = log(exp(1.0) + exp(2.0) + exp(3.0) + exp(0.0) + exp(3.0))
        #expect(abs(score.nll - (lse - 2.0)) < 1e-12)
        // Ties resolve to the lower id, matching a first-max argmax.
        #expect(score.argmax == 2)
        #expect(score.top.map(\.id) == [2, 4, 1])
        #expect(abs(score.top[0].logprob - (3.0 - lse)) < 1e-12)
        #expect(abs(score.top[2].logprob - (2.0 - lse)) < 1e-12)
    }

    @Test func softcapAppliesOnlyWhenPositive() {
        let logits: [Float] = [40, -10, 5]
        let capped = ReferenceScoring.score(logits: logits, gold: 2, softcap: 30, topK: 2)
        let c = { (x: Double) in 30 * tanh(x / 30) }
        let lse = log(exp(c(40)) + exp(c(-10)) + exp(c(5)))
        #expect(abs(capped.nll - (lse - c(5))) < 1e-9)
        let raw = ReferenceScoring.score(logits: logits, gold: 2, softcap: 0, topK: 2)
        let rawLse = 40 + log(1 + exp(-50.0) + exp(-35.0))
        #expect(abs(raw.nll - (rawLse - 5)) < 1e-9)
    }

    @Test func tokenLineIsOneJSONObject() throws {
        let score = ReferenceScoring.score(logits: [0, 1], gold: 0, softcap: 0, topK: 2)
        let line = ReferenceScoring.tokenLine(index: 7, token: 0, score: score)
        #expect(!line.contains("\n"))
        let object = try #require(
            try JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any])
        #expect(object["index"] as? Int == 7)
        #expect(object["token"] as? Int == 0)
        #expect(object["argmax"] as? Int == 1)
        #expect(abs((object["nll"] as? Double ?? 0) - score.nll) < 1e-15)
        let top = try #require(object["top"] as? [[Double]])
        #expect(top.count == 2 && top[0][0] == 1 && top[1][0] == 0)
    }

    @Test func summaryLineReportsMeanPerplexityAndArgmaxRate() throws {
        var summary = ReferenceScoreSummary()
        summary.add(nll: 0.5, argmaxMatches: true)
        summary.add(nll: 1.5, argmaxMatches: false)
        #expect(summary.tokens == 2)
        #expect(summary.meanNLL == 1.0)
        #expect(abs(summary.perplexity - exp(1.0)) < 1e-12)
        #expect(summary.argmaxRate == 0.5)
        let object = try #require(
            try JSONSerialization.jsonObject(with: Data(summary.line.utf8)) as? [String: Any])
        #expect(object["summary"] as? Bool == true)
        #expect(object["tokens"] as? Int == 2)
        #expect(object["mean_nll"] as? Double == 1.0)
        #expect(object["argmax_rate"] as? Double == 0.5)
    }

    @Test func scoringFlagsAreOffByDefaultAndValidated() throws {
        let plain = try Args.parse(["--model", "m.gturbo", "--prompt", "hi"])
        #expect(plain.scoreReference == nil && plain.scoreOut == nil)
        let scoring = try Args.parse(["--model", "m.gturbo", "--prompt", "hi",
            "--score-reference", "ref.txt", "--score-out", "out.jsonl",
            "--score-max-tokens", "64"])
        #expect(scoring.scoreReference == "ref.txt" && scoring.scoreOut == "out.jsonl")
        #expect(scoring.scoreMaxTokens == 64)
        #expect(try Args.parse(["--model", "m", "--prompt", "hi",
            "--score-reference", "r", "--score-out", "o"]).scoreMaxTokens == 128)
        #expect(throws: ArgsError.self) {
            _ = try Args.parse(["--model", "m", "--prompt", "hi", "--score-reference", "r"])
        }
        #expect(throws: ArgsError.self) {
            _ = try Args.parse(["--model", "m", "--prompt", "hi", "--score-out", "o"])
        }
        #expect(throws: ArgsError.self) {
            _ = try Args.parse(["--model", "m", "--messages-file", "x.json",
                "--score-reference", "r", "--score-out", "o"])
        }
    }

    @Test func compareScriptReportsDeltaAgreementKLAndP95() throws {
        let base = """
        {"index":0,"token":5,"nll":0.5,"argmax":5,"top":[[5,-0.5],[6,-1.0]]}
        {"index":1,"token":7,"nll":1.0,"argmax":7,"top":[[7,-0.2],[8,-2.0]]}
        {"summary":true,"tokens":2,"mean_nll":0.75,"perplexity":2.117,"argmax_rate":1.0}
        """
        let candidate = """
        {"index":0,"token":5,"nll":0.7,"argmax":5,"top":[[5,-0.7],[6,-0.8]]}
        {"index":1,"token":7,"nll":1.5,"argmax":8,"top":[[8,-0.3]]}
        {"summary":true,"tokens":2,"mean_nll":1.1,"perplexity":3.004,"argmax_rate":0.5}
        """
        #expect(try runCompare(base, candidate)
            == "tokens=2 mean_dnll=0.350000 argmax_agree=0.500 kl=0.152071 p95_dnll=0.500000")
        #expect(try runCompare(base, base)
            == "tokens=2 mean_dnll=0.000000 argmax_agree=1.000 kl=0.000000 p95_dnll=0.000000")
    }

    private func runCompare(_ base: String, _ candidate: String) throws -> String {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("nll-compare-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let baseURL = directory.appendingPathComponent("base.jsonl")
        let candidateURL = directory.appendingPathComponent("candidate.jsonl")
        try (base + "\n").write(to: baseURL, atomically: true, encoding: .utf8)
        try (candidate + "\n").write(to: candidateURL, atomically: true, encoding: .utf8)
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = ["python3", root.appendingPathComponent("Scripts/nll-compare.py").path,
                             baseURL.path, candidateURL.path]
        let pipe = Pipe()
        process.standardOutput = pipe
        try process.run()
        let output = pipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        #expect(process.terminationStatus == 0)
        return String(decoding: output, as: UTF8.self)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
