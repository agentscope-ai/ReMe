import Foundation
import Security

/// settings.json contains only references to this installation's Keychain items.
final class StudioSettings {
    private let service = "io.agentscope.reme.studio.connections"
    private var reconciled = false
    private var pending: [String: Data] = [:]
    private var file: URL {
        get throws {
            try FileManager.default.url(for: .applicationSupportDirectory, in: .userDomainMask,
                                        appropriateFor: nil, create: true).appendingPathComponent("settings.json")
        }
    }

    private func read() throws -> String? {
        do { return try String(contentsOf: file, encoding: .utf8) }
        catch let error as NSError where error.domain == NSCocoaErrorDomain && error.code == NSFileReadNoSuchFileError { return nil }
    }

    private func query(_ account: String) -> [String: Any] {
        [kSecClass as String: kSecClassGenericPassword, kSecAttrService as String: service,
         kSecAttrAccount as String: account]
    }

    private func account(_ endpoint: String, _ field: String, _ reference: String) -> String {
        [endpoint, field, reference].joined(separator: "\u{0}")
    }

    private func accounts(_ document: String?) throws -> Set<String> {
        guard let document else { return [] }
        guard let json = try JSONSerialization.jsonObject(with: Data(document.utf8)) as? [String: Any] else { throw CocoaError(.fileReadCorruptFile) }
        var result = Set<String>()
        guard let value = json["connections"] else { return result }
        guard let records = value as? [[String: Any]] else { throw CocoaError(.fileReadCorruptFile) }
        for record in records {
            guard let endpoint = record["endpoint"] as? String else { throw CocoaError(.fileReadCorruptFile) }
            for field in ["apiToken", "platformToken"] {
                if let ref = record[field] as? String { result.insert(account(endpoint, field, ref)) }
            }
        }
        return result
    }

    // Reclaim credentials left by a deleted file or an interrupted atomic replacement.
    private func reconcile(_ document: String?) throws {
        let keep = try accounts(document)
        let search: [String: Any] = [kSecClass as String: kSecClassGenericPassword,
                                     kSecAttrService as String: service, kSecReturnAttributes as String: true,
                                     kSecMatchLimit as String: kSecMatchLimitAll]
        var found: CFTypeRef?
        let status = SecItemCopyMatching(search as CFDictionary, &found)
        if status == errSecItemNotFound { return }
        try check(status)
        for row in found as? [[String: Any]] ?? [] {
            guard let id = row[kSecAttrAccount as String] as? String else { continue }
            let parts = id.components(separatedBy: "\u{0}")
            if parts.count == 3, ["apiToken", "platformToken"].contains(parts[1]), !keep.contains(id) {
                try check(SecItemDelete(query(id) as CFDictionary))
            }
        }
    }

    private func check(_ status: OSStatus) throws {
        if status != errSecSuccess { throw NSError(domain: NSOSStatusErrorDomain, code: Int(status)) }
    }

    func handle(_ action: String, _ payload: [String: Any]) throws -> [String: Any] {
        switch action {
        case "settings.read":
            let document = try read()
            if !reconciled, (try? reconcile(document)) != nil { reconciled = true }
            return ["success": true, "value": document as Any? ?? NSNull()]
        case "settings.replace":
            let previous = try read()
            guard previous == payload["previous"] as? String else { return ["success": true, "replaced": false] }
            guard let next = payload["value"] as? String else { throw CocoaError(.fileWriteUnknown) }
            let retained = try accounts(next)
            let removed = try accounts(previous).subtracting(retained)
            var inserted: [String] = []
            do {
                for id in retained {
                    guard let token = pending[id] else { continue }
                    var item = query(id)
                    item[kSecValueData as String] = token
                    item[kSecAttrAccessible as String] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
                    try check(SecItemAdd(item as CFDictionary, nil))
                    inserted.append(id)
                }
                try Data(next.utf8).write(to: file, options: [.atomic, .completeFileProtection])
            } catch {
                for id in inserted { SecItemDelete(query(id) as CFDictionary) }
                throw error
            }
            for id in removed { SecItemDelete(query(id) as CFDictionary) }
            pending.removeAll()
            return ["success": true, "replaced": true]
        default:
            guard let endpoint = payload["endpoint"] as? String, let field = payload["field"] as? String,
                  ["apiToken", "platformToken"].contains(field), let value = payload["value"] as? String
            else { throw CocoaError(.fileReadCorruptFile) }
            if action == "settings.seal" {
                let ref = UUID().uuidString
                pending[account(endpoint, field, ref)] = Data(value.utf8)
                return ["success": true, "value": ref]
            }
            guard action == "settings.open" else { throw CocoaError(.fileReadUnknown) }
            var item = query(account(endpoint, field, value))
            item[kSecReturnData as String] = true
            var result: CFTypeRef?
            try check(SecItemCopyMatching(item as CFDictionary, &result))
            guard let data = result as? Data, let token = String(data: data, encoding: .utf8)
            else { throw CocoaError(.fileReadCorruptFile) }
            return ["success": true, "value": token]
        }
    }
}
