import Foundation

// ---------------------------------------------------------------------------
// ElevenLabsSpeechEngine — streaming speech recognition via ElevenLabs
// Scribe v2 Realtime WebSocket API (16 kHz mono PCM16, server-side VAD).
//
// Credential resolution order:
//   1. Explicit override (e.g. Settings field)
//   2. ELEVENLABS_API_KEY environment variable
//   3. ~/.elevenlabs/api_key (written by `elevenlabs auth login` / talkback)
// ---------------------------------------------------------------------------

/// Resolves an ElevenLabs API key without touching third-party dependencies.
public enum ElevenLabsCredentials {
    public static func resolve(
        override: String? = nil,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        homeDirectory: URL = FileManager.default.homeDirectoryForCurrentUser
    ) -> String? {
        if let raw = override?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty {
            return raw
        }
        if let env = environment["ELEVENLABS_API_KEY"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !env.isEmpty {
            return env
        }
        let keyFile = homeDirectory.appendingPathComponent(".elevenlabs/api_key")
        if let data = try? Data(contentsOf: keyFile),
           let raw = String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines),
           !raw.isEmpty {
            return raw
        }
        return nil
    }

    public static func isConfigured(
        override: String? = nil,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        homeDirectory: URL = FileManager.default.homeDirectoryForCurrentUser
    ) -> Bool {
        resolve(override: override, environment: environment, homeDirectory: homeDirectory) != nil
    }
}

/// Transcription result emitted by ElevenLabs Scribe Realtime.
public struct ElevenLabsTranscriptionResult: Sendable, Equatable {
    public let text: String
    public let isFinal: Bool

    public init(text: String, isFinal: Bool) {
        self.text = text
        self.isFinal = isFinal
    }
}

/// Voice activity state inferred from ElevenLabs Scribe Realtime events.
public enum ElevenLabsVoiceActivity: Sendable, Equatable {
    case speech
    case nonSpeech
}

/// Parsed server event from the ElevenLabs Scribe Realtime WebSocket.
enum ElevenLabsServerEvent: Equatable, Sendable {
    case sessionStarted(sessionId: String?)
    case partial(String)
    case committed(String)
    case error(code: String, message: String)
    case ignored(String)
}

/// Errors raised by ElevenLabs STT / TTS engines.
public enum ElevenLabsVoiceError: Error, LocalizedError, Equatable {
    case missingApiKey
    case invalidURL(String)
    case serverError(code: String, message: String)
    case httpError(status: Int, body: String)
    case invalidAudio(String)

    public var errorDescription: String? {
        switch self {
        case .missingApiKey:
            return "ElevenLabs API key not found (set ELEVENLABS_API_KEY, ~/.elevenlabs/api_key, or Settings › Voice)"
        case .invalidURL(let raw):
            return "Invalid ElevenLabs URL: \(raw)"
        case .serverError(let code, let message):
            return "ElevenLabs error (\(code)): \(message)"
        case .httpError(let status, let body):
            return "ElevenLabs HTTP \(status): \(body)"
        case .invalidAudio(let reason):
            return "Invalid ElevenLabs audio payload: \(reason)"
        }
    }
}

/// Streaming ASR engine backed by ElevenLabs Scribe v2 Realtime WebSocket.
public final class ElevenLabsSpeechEngine: @unchecked Sendable {
    public static let defaultModelId = "scribe_v2_realtime"
    public static let sampleRate = 16_000
    /// Send 100 ms frames (1,600 samples at 16 kHz) to keep WS overhead low.
    static let chunkSamples = 1_600

    public let name = "elevenlabs-scribe-v2-realtime"

    private let apiKey: String
    private let language: String
    private let modelId: String
    private let silenceThresholdSecs: Double
    private let session: URLSession

    private let lock = NSLock()
    private var socket: URLSessionWebSocketTask?
    private var receiveTask: Task<Void, Never>?
    private var sendQueue: [Float] = []
    private var running = false
    private var speaking = false
    private var resultsStream: AsyncThrowingStream<ElevenLabsTranscriptionResult, Error>?
    private var resultsContinuation: AsyncThrowingStream<ElevenLabsTranscriptionResult, Error>.Continuation?
    private var vadStream: AsyncThrowingStream<ElevenLabsVoiceActivity, Error>?
    private var vadContinuation: AsyncThrowingStream<ElevenLabsVoiceActivity, Error>.Continuation?

    public init(
        apiKey: String,
        language: String = "en-US",
        modelId: String = ElevenLabsSpeechEngine.defaultModelId,
        silenceMs: Double = 500,
        session: URLSession = .shared
    ) {
        self.apiKey = apiKey
        self.language = language
        self.modelId = modelId
        self.silenceThresholdSecs = min(max(silenceMs / 1000.0, 0.3), 3.0)
        self.session = session
    }

    deinit { stop() }

    private func withLock<T>(_ body: () throws -> T) rethrows -> T {
        lock.lock()
        defer { lock.unlock() }
        return try body()
    }

    public var results: AsyncThrowingStream<ElevenLabsTranscriptionResult, Error> {
        withLock {
            if let resultsStream { return resultsStream }
            let (stream, continuation) = AsyncThrowingStream<ElevenLabsTranscriptionResult, Error>.makeStream()
            resultsStream = stream
            resultsContinuation = continuation
            return stream
        }
    }

    public var voiceActivity: AsyncThrowingStream<ElevenLabsVoiceActivity, Error> {
        withLock {
            if let vadStream { return vadStream }
            let (stream, continuation) = AsyncThrowingStream<ElevenLabsVoiceActivity, Error>.makeStream()
            vadStream = stream
            vadContinuation = continuation
            return stream
        }
    }

    /// Normalize BCP-47 identifier (e.g. "en-US", "es_CO") to ISO-639-1 ("en", "es").
    static func normalizeLanguageCode(_ bcp47: String) -> String? {
        let trimmed = bcp47.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        let primary = trimmed.split(whereSeparator: { $0 == "-" || $0 == "_" }).first.map(String.init) ?? trimmed
        let lowered = primary.lowercased()
        guard lowered.count == 2 || lowered.count == 3,
              lowered.allSatisfy({ $0.isASCII && $0.isLetter })
        else { return nil }
        return lowered
    }

    static func buildWebSocketURL(
        modelId: String = defaultModelId,
        language: String = "",
        silenceThresholdSecs: Double = 0.5
    ) throws -> URL {
        var components = URLComponents()
        components.scheme = "wss"
        components.host = "api.elevenlabs.io"
        components.path = "/v1/speech-to-text/realtime"
        var items: [URLQueryItem] = [
            URLQueryItem(name: "model_id", value: modelId),
            URLQueryItem(name: "audio_format", value: "pcm_16000"),
            URLQueryItem(name: "commit_strategy", value: "vad"),
            URLQueryItem(name: "vad_silence_threshold_secs", value: String(format: "%.2f", silenceThresholdSecs)),
        ]
        if let code = normalizeLanguageCode(language) {
            items.append(URLQueryItem(name: "language_code", value: code))
        }
        components.queryItems = items
        guard let url = components.url else {
            throw ElevenLabsVoiceError.invalidURL(components.description)
        }
        return url
    }

    /// Encode Float32 [-1, 1] mono samples into little-endian Int16 PCM base64.
    static func encodePCM16Base64(_ samples: [Float]) -> String {
        guard !samples.isEmpty else { return "" }
        var bytes = Data(capacity: samples.count * 2)
        for sample in samples {
            let clamped = min(max(sample, -1.0), 1.0)
            let scaled = clamped >= 0 ? clamped * 32767.0 : clamped * 32768.0
            var pcm = Int16(scaled.rounded()).littleEndian
            withUnsafeBytes(of: &pcm) { bytes.append(contentsOf: $0) }
        }
        return bytes.base64EncodedString()
    }

    /// Parse one JSON message from ElevenLabs Scribe v2 Realtime.
    static func parseServerMessage(_ text: String) -> ElevenLabsServerEvent {
        guard let data = text.data(using: .utf8),
              let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        else { return .ignored("non-json") }

        let type = (obj["message_type"] as? String) ?? (obj["type"] as? String) ?? ""
        switch type {
        case "session_started":
            return .sessionStarted(sessionId: obj["session_id"] as? String)
        case "partial_transcript":
            return .partial((obj["text"] as? String) ?? "")
        case "committed_transcript", "committed_transcript_with_timestamps":
            return .committed((obj["text"] as? String) ?? "")
        case "error", "auth_error", "quota_exceeded", "transcriber_error", "rate_limited", "input_error":
            let message = (obj["error"] as? String)
                ?? (obj["message"] as? String)
                ?? text
            return .error(code: type, message: message)
        default:
            return .ignored(type)
        }
    }

    static func makeAudioChunkPayload(samples: [Float], commit: Bool) -> String {
        let base64 = encodePCM16Base64(samples)
        let payload: [String: Any] = [
            "message_type": "input_audio_chunk",
            "audio_base_64": base64,
            "commit": commit,
            "sample_rate": sampleRate,
        ]
        guard let data = try? JSONSerialization.data(withJSONObject: payload),
              let text = String(data: data, encoding: .utf8)
        else { return "{}" }
        return text
    }

    /// Open the WebSocket connection and begin receiving transcript events.
    public func start() async throws {
        guard !apiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ElevenLabsVoiceError.missingApiKey
        }
        let url = try Self.buildWebSocketURL(
            modelId: modelId,
            language: language,
            silenceThresholdSecs: silenceThresholdSecs
        )
        var request = URLRequest(url: url)
        request.setValue(apiKey, forHTTPHeaderField: "xi-api-key")

        let task = session.webSocketTask(with: request)
        withLock {
            running = true
            speaking = false
            sendQueue.removeAll(keepingCapacity: true)
            socket = task
        }
        task.resume()
        let reader = Task<Void, Never> { [weak self] in
            await self?.receiveLoop(task)
        }
        withLock { receiveTask = reader }
    }

    /// Feed 16 kHz mono Float32 samples into the streaming WebSocket.
    public func analyze(samples: [Float]) {
        guard !samples.isEmpty else { return }
        let framesToSend: (URLSessionWebSocketTask, [[Float]])? = withLock {
            guard running, let socket else { return nil }
            sendQueue.append(contentsOf: samples)
            guard sendQueue.count >= Self.chunkSamples else { return nil }
            var batches: [[Float]] = []
            while sendQueue.count >= Self.chunkSamples {
                batches.append(Array(sendQueue.prefix(Self.chunkSamples)))
                sendQueue.removeFirst(Self.chunkSamples)
            }
            return (socket, batches)
        }
        guard let (socket, batches) = framesToSend else { return }
        for batch in batches {
            let text = Self.makeAudioChunkPayload(samples: batch, commit: false)
            socket.send(.string(text)) { _ in }
        }
    }

    /// Flush buffered samples and signal an explicit utterance commit.
    public func commit() {
        let pending: (URLSessionWebSocketTask, [Float])? = withLock {
            guard running, let socket else { return nil }
            let tail = sendQueue
            sendQueue.removeAll(keepingCapacity: true)
            return (socket, tail)
        }
        guard let (socket, tail) = pending else { return }
        let text = Self.makeAudioChunkPayload(samples: tail, commit: true)
        socket.send(.string(text)) { _ in }
    }

    /// Close the WebSocket and finish the output streams.
    public func stop() {
        let (task, reader, rCont, vCont) = withLock { () -> (
            URLSessionWebSocketTask?,
            Task<Void, Never>?,
            AsyncThrowingStream<ElevenLabsTranscriptionResult, Error>.Continuation?,
            AsyncThrowingStream<ElevenLabsVoiceActivity, Error>.Continuation?
        ) in
            running = false
            speaking = false
            sendQueue.removeAll()
            let t = socket
            let r = receiveTask
            let rc = resultsContinuation
            let vc = vadContinuation
            socket = nil
            receiveTask = nil
            resultsStream = nil
            resultsContinuation = nil
            vadStream = nil
            vadContinuation = nil
            return (t, r, rc, vc)
        }
        reader?.cancel()
        task?.cancel(with: .goingAway, reason: nil)
        rCont?.finish()
        vCont?.finish()
    }

    private func receiveLoop(_ task: URLSessionWebSocketTask) async {
        while !Task.isCancelled {
            let message: URLSessionWebSocketTask.Message
            do {
                message = try await task.receive()
            } catch {
                let active = withLock { running && socket === task }
                if active {
                    finishStreams(error: error)
                }
                return
            }
            let rawText: String? = switch message {
            case .string(let s): s
            case .data(let d): String(data: d, encoding: .utf8)
            @unknown default: nil
            }
            guard let rawText else { continue }
            switch Self.parseServerMessage(rawText) {
            case .sessionStarted, .ignored:
                break
            case .partial(let text):
                let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty {
                    let (rCont, vCont, emitSpeech) = withLock { () -> (
                        AsyncThrowingStream<ElevenLabsTranscriptionResult, Error>.Continuation?,
                        AsyncThrowingStream<ElevenLabsVoiceActivity, Error>.Continuation?,
                        Bool
                    ) in
                        let newlySpeaking = !speaking
                        speaking = true
                        return (resultsContinuation, vadContinuation, newlySpeaking)
                    }
                    if emitSpeech { vCont?.yield(.speech) }
                    rCont?.yield(ElevenLabsTranscriptionResult(text: trimmed, isFinal: false))
                }
            case .committed(let text):
                let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
                let (rCont, vCont, wasSpeaking) = withLock { () -> (
                    AsyncThrowingStream<ElevenLabsTranscriptionResult, Error>.Continuation?,
                    AsyncThrowingStream<ElevenLabsVoiceActivity, Error>.Continuation?,
                    Bool
                ) in
                    let prev = speaking
                    speaking = false
                    return (resultsContinuation, vadContinuation, prev)
                }
                if !trimmed.isEmpty {
                    rCont?.yield(ElevenLabsTranscriptionResult(text: trimmed, isFinal: true))
                }
                if wasSpeaking {
                    vCont?.yield(.nonSpeech)
                }
            case .error(let code, let detail):
                finishStreams(error: ElevenLabsVoiceError.serverError(code: code, message: detail))
                return
            }
        }
    }

    private func finishStreams(error: Error) {
        let (rCont, vCont) = withLock { () -> (
            AsyncThrowingStream<ElevenLabsTranscriptionResult, Error>.Continuation?,
            AsyncThrowingStream<ElevenLabsVoiceActivity, Error>.Continuation?
        ) in
            running = false
            speaking = false
            let rc = resultsContinuation
            let vc = vadContinuation
            resultsContinuation = nil
            vadContinuation = nil
            return (rc, vc)
        }
        rCont?.finish(throwing: error)
        vCont?.finish(throwing: error)
    }
}
