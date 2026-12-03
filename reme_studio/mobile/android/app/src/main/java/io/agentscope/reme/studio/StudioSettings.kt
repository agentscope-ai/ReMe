package io.agentscope.reme.studio

import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.AtomicFile
import android.util.Base64
import org.json.JSONObject
import java.io.File
import java.security.KeyStore
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

internal class StudioSettings(directory: File) {
    private val file = AtomicFile(File(directory, "settings.json"))
    private val alias = "ReMeStudioConnections"

    private fun read(): String? = try { file.readFully().toString(Charsets.UTF_8) }
        catch (error: java.io.FileNotFoundException) { if (file.baseFile.exists()) throw error else null }

    private fun key(create: Boolean): SecretKey {
        val store = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
        (store.getKey(alias, null) as? SecretKey)?.let { return it }
        check(create)
        return KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore").run {
            init(KeyGenParameterSpec.Builder(alias, KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT)
                .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE).build())
            generateKey()
        }
    }

    fun handle(message: JSONObject): JSONObject {
        val action = message.getString("action")
        val reply = JSONObject()
        if (action == "settings.read") return reply.put("value", read() ?: JSONObject.NULL)
        if (action == "settings.replace") {
            val expected = if (message.isNull("previous")) null else message.getString("previous")
            if (read() != expected) return reply.put("replaced", false)
            val bytes = message.getString("value").toByteArray()
            val stream = file.startWrite()
            try { stream.write(bytes); file.finishWrite(stream) }
            catch (error: Exception) { file.failWrite(stream); throw error }
            return reply.put("replaced", true)
        }
        val value = message.getString("value")
        val field = message.getString("field")
        require(field == "apiToken" || field == "platformToken")
        val scope = (message.getString("endpoint") + "\u0000" + field).toByteArray()
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        val result = when (action) {
            "settings.seal" -> {
                cipher.init(Cipher.ENCRYPT_MODE, key(true))
                cipher.updateAAD(scope)
                Base64.encodeToString(cipher.iv + cipher.doFinal(value.toByteArray()), Base64.NO_WRAP)
            }
            "settings.open" -> {
                val bytes = Base64.decode(value, Base64.NO_WRAP)
                cipher.init(Cipher.DECRYPT_MODE, key(false), GCMParameterSpec(128, bytes, 0, 12))
                cipher.updateAAD(scope)
                cipher.doFinal(bytes, 12, bytes.size - 12).toString(Charsets.UTF_8)
            }
            else -> error("Unknown settings operation")
        }
        return reply.put("value", result)
    }
}
