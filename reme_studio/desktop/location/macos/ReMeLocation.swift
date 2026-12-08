import AppKit
import CoreLocation
import Foundation

final class LocationRequest: NSObject, NSApplicationDelegate, CLLocationManagerDelegate {
    private let manager = CLLocationManager()
    private let prompt = CommandLine.arguments.contains("--prompt")
    private var requested = false
    private var locating = false
    private var completed = false

    func applicationDidFinishLaunching(_ notification: Notification) {
        if prompt { NSApp.activate(ignoringOtherApps: true) }
        _ = Timer.scheduledTimer(withTimeInterval: prompt ? 85 : 14, repeats: false) { [weak self] _ in
            self?.finish(["status": "unavailable"])
        }
        manager.desiredAccuracy = kCLLocationAccuracyHundredMeters
        manager.delegate = self
        authorized()
    }

    func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        authorized()
    }

    private func authorized() {
        guard !completed else { return }
        switch manager.authorizationStatus {
        case .notDetermined:
            if !prompt {
                finish(["status": "permission"])
            } else if !requested {
                requested = true
                manager.requestWhenInUseAuthorization()
            }
        case .authorizedAlways, .authorizedWhenInUse:
            if !locating {
                locating = true
                manager.requestLocation()
            }
        default:
            finish(["status": "permission"])
        }
    }

    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        guard let fix = locations.last, fix.horizontalAccuracy >= 0 else {
            finish(["status": "unavailable"])
            return
        }
        finish([
            "status": "ok",
            "latitude": fix.coordinate.latitude,
            "longitude": fix.coordinate.longitude,
            "accuracy_m": fix.horizontalAccuracy,
            "timestamp": fix.timestamp.timeIntervalSince1970 * 1000,
        ])
    }

    func locationManager(_ manager: CLLocationManager, didFailWithError error: Error) {
        finish(["status": (error as? CLError)?.code == .denied ? "permission" : "unavailable"])
    }

    private func finish(_ data: [String: Any]) {
        guard !completed else { return }
        completed = true
        if let bytes = try? JSONSerialization.data(withJSONObject: data) {
            FileHandle.standardOutput.write(bytes)
        }
        NSApp.terminate(nil)
    }
}

let app = NSApplication.shared
let request = LocationRequest()
app.setActivationPolicy(.accessory)
app.delegate = request
app.run()
