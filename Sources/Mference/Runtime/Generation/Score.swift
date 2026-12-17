import Foundation
import Metal

/// Result of an offline scoring pass: the model's mean negative
/// log-likelihood over a token sequence, and the perplexity derived from it.
public struct ScoringResult: Sendable, Equatable {
    public let tokens: Int
    public let sumNLL: Double
    public init(tokens: Int, sumNLL: Double) {
        self.tokens = tokens
        self.sumNLL = sumNLL
    }
    public var meanNLL: Double { tokens > 0 ? sumNLL / Double(tokens) : 0 }
    public var perplexity: Double { tokens > 0 ? exp(meanNLL) : 0 }
}

/// Offline quality harness: score every token of `promptIds` under the model,
/// exactly as stored, and return the summed negative log-likelihood.
///
/// This is the matter-stream quality surface. It reads the *given* token's
/// probability, so it measures the model as the streaming runtime actually
/// computes it (including any expert-cache residency behaviour): run it at two
/// `--expert-cache-slots` values and the results must match, which is the
/// streaming path's lossless guarantee. It decodes nothing.
///
/// `config` must carry no history penalties (`repeatLastN == 0` or empty
/// history), so the sampler's probability buffer is the model's own softcap +
/// softmax over the vocabulary.
public func runScoring(producer: any LogitProducer,
                       promptIds: [Int32],
                       context: MetalContext,
                       scratch: RawCompletionScratch,
                       vocab: Int,
                       config: GenerationConfig) async throws -> ScoringResult {
    guard promptIds.count >= 2 else { throw GeneratorError.emptyPrompt }
    producer.reset()
    var sum = 0.0
    let n = promptIds.count - 1
    for i in 0..<n {
        try Task.checkCancellation()
        try await producer.produce(token: promptIds[i], position: i, into: scratch.logits)
        let target = Int(promptIds[i + 1])
        guard target >= 0, target < vocab else { continue }
        let p = scoreGivenTokenProbability(scratch: scratch, context: context,
                                           config: config, vocab: vocab, target: target)
        sum += -log(max(p, 1e-12))
    }
    return ScoringResult(tokens: n, sumNLL: sum)
}

/// Synchronous probability readback (mirrors `sampleOnce`): the sampler's
/// `probs` buffer holds softmax(softcap(logits)) when history penalties are
/// off, and neither sample kernel writes back into it, so `probs[target]` is
/// the model's own probability for the given token.
private func scoreGivenTokenProbability(scratch: RawCompletionScratch,
                                        context: MetalContext,
                                        config: GenerationConfig,
                                        vocab: Int,
                                        target: Int) -> Double {
    let cb = context.queue.makeCommandBuffer()!
    scratch.sampler.sample(commandBuffer: cb,
                           logits: scratch.logits,
                           probs: scratch.probs,
                           history: [],
                           config: config,
                           position: 0,
                           outToken: scratch.outToken)
    cb.commit()
    cb.waitUntilCompleted()
    let probs = scratch.probs.contents().bindMemory(to: Float16.self, capacity: vocab)
    return Double(probs[target])
}
