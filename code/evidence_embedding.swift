import Foundation
import NaturalLanguage

// A long-lived, offline scorer. The operating system supplies the trained weights.
guard let model = NLEmbedding.wordEmbedding(for: .english) else {
    exit(2)
}
struct Input: Decodable { let query: [String]; let documents: [[String]] }
struct Scores: Encodable { let revision: Int; let dimensions: Int; let lookups: Int; let scores: [Double] }
var vocabulary = [String: [Double]]()
func vector(_ words: [String]) -> [Double] {
    var sum = [Double](repeating: 0, count: model.dimension)
    for word in Set(words).sorted() {
        if vocabulary[word] == nil { vocabulary[word] = model.vector(for: word) ?? [] }
        guard let v = vocabulary[word], v.count == sum.count else { continue }
        let norm = sqrt(v.reduce(0) { $0 + $1 * $1 })
        if norm > 0 { for i in v.indices { sum[i] += v[i] / norm } }
    }
    let norm = sqrt(sum.reduce(0) { $0 + $1 * $1 })
    return norm > 0 ? sum.map { $0 / norm } : sum
}
while let line = readLine() {
    autoreleasepool {
        do {
            let input = try JSONDecoder().decode(Input.self, from: Data(line.utf8))
            let prior = vocabulary.count
            let q = vector(input.query)
            let scores = input.documents.map { doc in zip(q, vector(doc)).reduce(0) { $0 + $1.0 * $1.1 } }
            let output = Scores(revision: model.revision, dimensions: model.dimension,
                                lookups: vocabulary.count - prior, scores: scores)
            let data = try JSONEncoder().encode(output)
            print(String(decoding: data, as: UTF8.self)); fflush(stdout)
        } catch { print("{}"); fflush(stdout) }
    }
}
