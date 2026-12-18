// Compress the joined video for the page. The first frames run at 25 a second and the rest at 30. macOS only.
//
//     swift scripts/video_join.swift runs/joined.mp4 demo/data/sf/clip.mp4 180
import AVFoundation

let arguments = CommandLine.arguments, slow = Int(arguments[3])!
let source = AVURLAsset(url: URL(fileURLWithPath: arguments[1])), target = URL(fileURLWithPath: arguments[2])
try? FileManager.default.removeItem(at: target)
let reader = try AVAssetReader(asset: source)
let frames = AVAssetReaderTrackOutput(track: source.tracks(withMediaType: .video)[0],
                                      outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange])
reader.add(frames)
let writer = try AVAssetWriter(outputURL: target, fileType: .mp4)
writer.shouldOptimizeForNetworkUse = true
let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
  AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: 1920, AVVideoHeightKey: 1080,
  AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: 8_000_000, AVVideoMaxKeyFrameIntervalKey: 10, AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel]])
input.expectsMediaDataInRealTime = false
writer.add(input)
reader.startReading()
writer.startWriting()
writer.startSession(atSourceTime: .zero)
var n = 0
let done = DispatchGroup()
done.enter()
input.requestMediaDataWhenReady(on: DispatchQueue(label: "frames")) {
  while input.isReadyForMoreMediaData {
    guard let frame = frames.copyNextSampleBuffer() else { input.markAsFinished(); done.leave(); return }
    let time = n < slow ? Double(n) / 25 : Double(slow) / 25 + Double(n - slow) / 30
    var timing = CMSampleTimingInfo(duration: CMTime(seconds: n < slow ? 1.0 / 25 : 1.0 / 30, preferredTimescale: 600),
                                    presentationTimeStamp: CMTime(seconds: time, preferredTimescale: 600), decodeTimeStamp: .invalid)
    var timed: CMSampleBuffer?
    CMSampleBufferCreateCopyWithNewTiming(allocator: nil, sampleBuffer: frame, sampleTimingEntryCount: 1, sampleTimingArray: &timing, sampleBufferOut: &timed)
    input.append(timed!)
    n += 1
  }
}
done.wait()
let finished = DispatchSemaphore(value: 0)
writer.finishWriting { finished.signal() }
finished.wait()
print(n, "frames", writer.error.map { "\($0)" } ?? "")
