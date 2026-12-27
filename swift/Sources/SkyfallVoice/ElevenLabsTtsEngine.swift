import Foundation

// ---------------------------------------------------------------------------
// ElevenLabsTtsEngine — low-latency ElevenLabs text-to-speech returning
// raw 24 kHz mono Float32 PCM samples compatible with Skyfall's
// ReplySynthesis / SherpaTtsPlayback sentence-ahead audio pipeline.
// ---------------------------------------------------------------------------

public actor ElevenLabsTtsEngine {
    /// George — crisp, neutral default ElevenLabs voice.
    public static let defaultVoiceId = "JBFqnCBsd6RMkjVDRZzb"
    /// Low-latency Flash v2.5 (~75 ms TTFB, multilingual).
    public static let defaultModelId = "eleven_flash_v2_5"
    public static let outputSampleRate: Int32 = 24_000

    private let apiKey: String
    private let voiceId: String
    private let modelId: String
    private let session: URLSession
    private let cancelLock = NSLock()
    private nonisolated(unsafe) var activeTask: Task<(Data, URLResponse), Error>?

    public init(
        apiKey: String,
        voiceId: String = ElevenLabsTtsEngine.defaultVoiceId,
        modelId: String = ElevenLabsTtsEngine.defaultModelId,
        session: URLSession = .shared
    ) {
        self.apiKey = apiKey
        let trimmedVoice = voiceId.trimmingCharacters(in: .whitespacesAndNewlines)
        self.voiceId = trimmedVoice.isEmpty ? Self.defaultVoiceId : trimmedVoice
        self.modelId = modelId
        self.session = session
    }

    /// ElevenLabs TTS speed accepts 0.7..1.2; clamp gently to avoid HTTP 422.
    static func clampedSpeed(_ speed: Float) -> Double {
        min(max(Double(speed), 0.7), 1.2)
    }

    static func buildRequest(
        text: String,
        apiKey: String,
        voiceId: String,
        modelId: String,
        speed: Float
    ) throws -> URLRequest {
        let encodedVoice = voiceId.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? voiceId
        var components = URLComponents()
        components.scheme = "https"
        components.host = "api.elevenlabs.io"
        components.path = "/v1/text-to-speech/\(encodedVoice)"
        components.queryItems = [URLQueryItem(name: "output_format", value: "pcm_24000")]
        guard let url = components.url else {
            throw ElevenLabsVoiceError.invalidURL(components.description)
        }
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.timeoutInterval = 20
        request.setValue(apiKey, forHTTPHeaderField: "xi-api-key")
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("application/octet-stream", forHTTPHeaderField: "Accept")
        let body: [String: Any] = [
            "text": text,
            "model_id": modelId,
            "voice_settings": [
                "speed": clampedSpeed(speed),
            ],
        ]
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        return request
    }

    /// Decode little-endian signed 16-bit PCM bytes into normalized Float32 [-1, 1].
    static func decodePCM16(_ data: Data) throws -> [Float] {
        guard data.count >= 2 else {
            throw ElevenLabsVoiceError.invalidAudio("empty PCM response")
        }
        let sampleCount = data.count / 2
        var samples = [Float](repeating: 0, count: sampleCount)
        data.withUnsafeBytes { raw in
            let bytes = raw.bindMemory(to: UInt8.self)
            for i in 0..<sampleCount {
                let lo = UInt16(bytes[i * 2])
                let hi = UInt16(bytes[i * 2 + 1]) << 8
                let value = Int16(bitPattern: lo | hi)
                samples[i] = Float(value) / 32768.0
            }
        }
        return samples
    }

    public func generate(
        _ text: String,
        speakerId: Int32 = 0,
        speed: Float = 1.0
    ) async throws -> (samples: [Float], sampleRate: Int32) {
        _ = speakerId
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return ([], Self.outputSampleRate)
        }
        guard !apiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ElevenLabsVoiceError.missingApiKey
        }
        let request = try Self.buildRequest(
            text: trimmed,
            apiKey: apiKey,
            voiceId: voiceId,
            modelId: modelId,
            speed: speed
        )
        let fetch = Task { [session] in
            try await session.data(for: request)
        }
        setActiveTask(fetch)
        defer { clearActiveTask(fetch) }
        let (data, response) = try await fetch.value
        if let http = response as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
            let preview = String(data: data.prefix(240), encoding: .utf8) ?? ""
            throw ElevenLabsVoiceError.httpError(status: http.statusCode, body: preview)
        }
        let samples = try Self.decodePCM16(data)
        return (samples, Self.outputSampleRate)
    }

    public nonisolated func cancelGeneration() {
        cancelLock.lock()
        let current = activeTask
        activeTask = nil
        cancelLock.unlock()
        current?.cancel()
    }

    private func setActiveTask(_ task: Task<(Data, URLResponse), Error>) {
        cancelLock.lock()
        activeTask = task
        cancelLock.unlock()
    }

    private func clearActiveTask(_ task: Task<(Data, URLResponse), Error>) {
        cancelLock.lock()
        if activeTask == task { activeTask = nil }
        cancelLock.unlock()
    }
}
