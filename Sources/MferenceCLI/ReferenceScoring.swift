import Foundation
import Metal
import Mference

/// Host-side maths and JSONL lines for `--score-reference`: teacher-forced
/// scoring of a fixed reference continuation, so a lossy decode change is
/// judged by per-token NLL instead of output identity.
enum ReferenceScoring {
    struct Logprob: Equatable {
        let id: Int32
        let logprob: Double
    }

    struct TokenScore: Equatable {
        /// −log softmax at the gold token, in nats.
        let nll: Double
        let argmax: Int32
        /// Highest `topK` log-probabilities, descending; ties keep the lower id.
        let top: [Logprob]
    }

    /// Log-softmax in Double over pre-softcap logits. `softcap > 0` applies
    /// `softcap * tanh(x / softcap)` first, as the sampler does.
    static func score(logits: [Float], gold: Int32, softcap: Float, topK: Int) -> TokenScore {
        let cap = Double(softcap)
        let values = cap > 0
            ? logits.map { cap * tanh(Double($0) / cap) }
            : logits.map(Double.init)
        var argmax = 0
        for i in values.indices where values[i] > values[argmax] { argmax = i }
        let peak = values[argmax]
        var total = 0.0
        for v in values { total += exp(v - peak) }
        let logZ = peak + log(total)
        let ranked = values.indices.sorted {
            values[$0] != values[$1] ? values[$0] > values[$1] : $0 < $1
        }.prefix(topK)
        return TokenScore(nll: logZ - values[Int(gold)],
                          argmax: Int32(argmax),
                          top: ranked.map { Logprob(id: Int32($0), logprob: values[$0] - logZ) })
    }

    static func tokenLine(index: Int, token: Int32, score: TokenScore) -> String {
        let top = score.top.map { "[\($0.id),\($0.logprob)]" }.joined(separator: ",")
        return "{\"index\":\(index),\"token\":\(token),\"nll\":\(score.nll),"
            + "\"argmax\":\(score.argmax),\"top\":[\(top)]}"
    }
}

enum ReferenceScoringError: Error {
    case logitsBufferUnavailable
}

struct ReferenceScoreSummary {
    private(set) var tokens = 0
    private var nllSum = 0.0
    private var matches = 0

    mutating func add(nll: Double, argmaxMatches: Bool) {
        tokens += 1
        nllSum += nll
        if argmaxMatches { matches += 1 }
    }

    var meanNLL: Double { tokens > 0 ? nllSum / Double(tokens) : 0 }
    var perplexity: Double { exp(meanNLL) }
    var argmaxRate: Double { tokens > 0 ? Double(matches) / Double(tokens) : 0 }

    var line: String {
        "{\"summary\":true,\"tokens\":\(tokens),\"mean_nll\":\(meanNLL),"
            + "\"perplexity\":\(perplexity),\"argmax_rate\":\(argmaxRate)}"
    }
}

/// Teacher-forced scoring. Prefills all but the last prompt token, then runs
/// the per-token decode path (`produce`) for the last prompt token and each
/// reference token in turn, so every scored distribution comes from the same
/// decode function a lossy change alters. The runner must write full logits
/// (`forceLogitsHead`). Returns the summary; writes one JSONL line per token.
func scoreReference(producer: any LogitProducer,
                    tokenizer: MFTokenizer,
                    promptIds: [Int32],
                    referenceIds: [Int32],
                    context: MetalContext,
                    scratch: RawCompletionScratch,
                    prefillConfig: PrefillRuntimeConfig,
                    vocab: Int,
                    softcap: Float,
                    out: FileHandle) async throws -> ReferenceScoreSummary {
    var position = 0
    if promptIds.count > 1 {
        // A one-token greedy completion is only the prefill vehicle: it stops
        // at maxNewTokens before it decodes anything, leaving the KV cursor at
        // promptIds.count - 1.
        var prefill = GenerationConfig.defaults
        prefill.temperature = 0
        prefill.maxNewTokens = 1
        prefill.repeatLastN = 0
        let result = try await runRawCompletion(
            producer: producer, tokenizer: tokenizer,
            promptIds: Array(promptIds.dropLast()), config: prefill,
            context: context, scratch: scratch, prefillConfig: prefillConfig) { _ in }
        position = result.kvPosition
    } else {
        producer.reset()
    }
    // The scratch logits buffer is internal to Mference; decode into our own.
    guard let logitsBuffer = context.device.makeBuffer(length: vocab * MemoryLayout<Float16>.size,
                                                       options: .storageModeShared) else {
        throw ReferenceScoringError.logitsBufferUnavailable
    }
    var summary = ReferenceScoreSummary()
    var input = promptIds[promptIds.count - 1]
    for (index, gold) in referenceIds.enumerated() {
        try Task.checkCancellation()
        try await producer.produce(token: input, position: position, into: logitsBuffer)
        position += 1
        let logits = UnsafeBufferPointer(
            start: logitsBuffer.contents().assumingMemoryBound(to: Float16.self), count: vocab)
        let score = ReferenceScoring.score(logits: logits.map(Float.init), gold: gold,
                                           softcap: softcap, topK: 32)
        out.write(Data((ReferenceScoring.tokenLine(index: index, token: gold, score: score) + "\n").utf8))
        summary.add(nll: score.nll, argmaxMatches: score.argmax == gold)
        input = gold
    }
    out.write(Data((summary.line + "\n").utf8))
    return summary
}
