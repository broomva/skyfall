import Foundation
import XCTest
@testable import SkyfallVoice

final class ElevenLabsVoiceTests: XCTestCase {
    func testCredentialResolutionPrecedence() throws {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("skyfall-el-test-\(UUID().uuidString)")
        let elDir = tmp.appendingPathComponent(".elevenlabs")
        try FileManager.default.createDirectory(at: elDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }
        try "file-key-123\n".write(
            to: elDir.appendingPathComponent("api_key"), atomically: true, encoding: .utf8
        )

        // 1. Explicit override wins over env and file.
        XCTAssertEqual(
            ElevenLabsCredentials.resolve(
                override: "  override-key  ",
                environment: ["ELEVENLABS_API_KEY": "env-key"],
                homeDirectory: tmp
            ),
            "override-key"
        )
        // 2. Env wins over file when override is empty.
        XCTAssertEqual(
            ElevenLabsCredentials.resolve(
                override: "   ",
                environment: ["ELEVENLABS_API_KEY": "env-key"],
                homeDirectory: tmp
            ),
            "env-key"
        )
        // 3. ~/.elevenlabs/api_key fallback works when env is absent.
        XCTAssertEqual(
            ElevenLabsCredentials.resolve(
                override: nil,
                environment: [:],
                homeDirectory: tmp
            ),
            "file-key-123"
        )
        // 4. Nil when none exist.
        let empty = FileManager.default.temporaryDirectory
            .appendingPathComponent("skyfall-el-empty-\(UUID().uuidString)")
        XCTAssertNil(ElevenLabsCredentials.resolve(override: nil, environment: [:], homeDirectory: empty))
    }

    func testLanguageCodeNormalizationAndWebSocketURL() throws {
        XCTAssertEqual(ElevenLabsSpeechEngine.normalizeLanguageCode("en-US"), "en")
        XCTAssertEqual(ElevenLabsSpeechEngine.normalizeLanguageCode("es_CO"), "es")
        XCTAssertEqual(ElevenLabsSpeechEngine.normalizeLanguageCode("zh-Hans-CN"), "zh")
        XCTAssertNil(ElevenLabsSpeechEngine.normalizeLanguageCode(""))

        let url = try ElevenLabsSpeechEngine.buildWebSocketURL(
            modelId: "scribe_v2_realtime",
            language: "en-US",
            silenceThresholdSecs: 0.5
        )
        let components = try XCTUnwrap(URLComponents(url: url, resolvingAgainstBaseURL: false))
        XCTAssertEqual(components.scheme, "wss")
        XCTAssertEqual(components.host, "api.elevenlabs.io")
        XCTAssertEqual(components.path, "/v1/speech-to-text/realtime")
        let query = Dictionary(uniqueKeysWithValues: (components.queryItems ?? []).map { ($0.name, $0.value ?? "") })
        XCTAssertEqual(query["model_id"], "scribe_v2_realtime")
        XCTAssertEqual(query["audio_format"], "pcm_16000")
        XCTAssertEqual(query["commit_strategy"], "vad")
        XCTAssertEqual(query["language_code"], "en")
    }

    func testPCM16RoundTripAndClamping() throws {
        let input: [Float] = [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5]
        let b64 = ElevenLabsSpeechEngine.encodePCM16Base64(input)
        let data = try XCTUnwrap(Data(base64Encoded: b64))
        XCTAssertEqual(data.count, input.count * 2)

        let decoded = try ElevenLabsTtsEngine.decodePCM16(data)
        XCTAssertEqual(decoded.count, input.count)
        XCTAssertEqual(decoded[0], -1.0, accuracy: 0.001)
        XCTAssertEqual(decoded[1], -1.0, accuracy: 0.001)
        XCTAssertEqual(decoded[2], -0.5, accuracy: 0.001)
        XCTAssertEqual(decoded[3], 0.0, accuracy: 0.001)
        XCTAssertEqual(decoded[4], 0.5, accuracy: 0.001)
        XCTAssertEqual(decoded[5], 32767.0 / 32768.0, accuracy: 0.001)
        XCTAssertEqual(decoded[6], 32767.0 / 32768.0, accuracy: 0.001)
    }

    func testServerMessageParsing() {
        XCTAssertEqual(
            ElevenLabsSpeechEngine.parseServerMessage(#"{"message_type":"session_started","session_id":"abc"}"#),
            .sessionStarted(sessionId: "abc")
        )
        XCTAssertEqual(
            ElevenLabsSpeechEngine.parseServerMessage(#"{"message_type":"partial_transcript","text":"open safari"}"#),
            .partial("open safari")
        )
        XCTAssertEqual(
            ElevenLabsSpeechEngine.parseServerMessage(#"{"message_type":"committed_transcript","text":"open safari"}"#),
            .committed("open safari")
        )
        XCTAssertEqual(
            ElevenLabsSpeechEngine.parseServerMessage(#"{"message_type":"auth_error","error":"bad key"}"#),
            .error(code: "auth_error", message: "bad key")
        )
    }

    func testTtsEngineRequestAndMockedPCMDecode() async throws {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [MockElevenLabsURLProtocol.self]
        let session = URLSession(configuration: config)

        // Two PCM16 samples: 16384 (~0.5) and -16384 (-0.5)
        let pcm = Data([0x00, 0x40, 0x00, 0xC0])
        MockElevenLabsURLProtocol.handler = { request in
            XCTAssertEqual(request.httpMethod, "POST")
            XCTAssertEqual(request.value(forHTTPHeaderField: "xi-api-key"), "test-key")
            XCTAssertEqual(request.url?.path, "/v1/text-to-speech/voice123")
            XCTAssertEqual(request.url?.query, "output_format=pcm_24000")
            let response = HTTPURLResponse(
                url: request.url!, statusCode: 200, httpVersion: nil, headerFields: nil
            )!
            return (response, pcm)
        }

        let engine = ElevenLabsTtsEngine(apiKey: "test-key", voiceId: "voice123", session: session)
        let out = try await engine.generate("Done.", speakerId: 0, speed: 1.5)
        XCTAssertEqual(out.sampleRate, 24_000)
        XCTAssertEqual(out.samples.count, 2)
        XCTAssertEqual(out.samples[0], 0.5, accuracy: 0.001)
        XCTAssertEqual(out.samples[1], -0.5, accuracy: 0.001)
    }

    func testTtsEngineSurfacesHTTPFailure() async {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [MockElevenLabsURLProtocol.self]
        let session = URLSession(configuration: config)

        MockElevenLabsURLProtocol.handler = { request in
            let response = HTTPURLResponse(
                url: request.url!, statusCode: 401, httpVersion: nil, headerFields: nil
            )!
            return (response, Data("unauthorized".utf8))
        }

        let engine = ElevenLabsTtsEngine(apiKey: "bad-key", session: session)
        do {
            _ = try await engine.generate("Hello")
            XCTFail("Expected HTTP 401 error")
        } catch let error as ElevenLabsVoiceError {
            XCTAssertEqual(error, .httpError(status: 401, body: "unauthorized"))
        } catch {
            XCTFail("Unexpected error: \(error)")
        }
    }
}

private final class MockElevenLabsURLProtocol: URLProtocol, @unchecked Sendable {
    nonisolated(unsafe) static var handler: ((URLRequest) throws -> (HTTPURLResponse, Data))?

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        guard let handler = Self.handler else {
            client?.urlProtocol(self, didFailWithError: URLError(.badServerResponse))
            return
        }
        do {
            let (response, data) = try handler(request)
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: data)
            client?.urlProtocolDidFinishLoading(self)
        } catch {
            client?.urlProtocol(self, didFailWithError: error)
        }
    }

    override func stopLoading() {}
}
