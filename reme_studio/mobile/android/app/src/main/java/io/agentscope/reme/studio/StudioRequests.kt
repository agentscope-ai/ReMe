package io.agentscope.reme.studio

import android.util.Base64
import org.json.JSONObject
import java.io.InputStream
import java.net.URI
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import javax.net.ssl.HttpsURLConnection

/** Use native streaming for cloud gateways that intercept WebView preflights. */
internal class StudioRequests {
    private class Request(val connection: HttpsURLConnection) {
        @Volatile var stream: InputStream? = null
    }

    private val requests = ConcurrentHashMap<Int, Request>()
    private val executor = Executors.newCachedThreadPool()
    private val studioHost = Regex("""(?:studio-[a-z0-9-]+\.api-inference\.modelscope\.net|[a-z0-9-]+\.hf\.space)""")

    fun handle(message: JSONObject, complete: (Boolean, JSONObject) -> Unit) {
        val id = message.optInt("requestId", -1)
        if (id < 0) return complete(false, JSONObject())
        when (message.optString("action")) {
            "request.open" -> {
                val uri = runCatching { URI(message.getString("url")) }.getOrNull()
                val method = message.optString("method")
                if (uri == null || uri.scheme != "https" || uri.userInfo != null || uri.port !in setOf(-1, 443) ||
                    !studioHost.matches(uri.host.orEmpty()) || method !in setOf("GET", "POST")
                ) return complete(false, JSONObject())
                val request = Request(uri.toURL().openConnection() as HttpsURLConnection)
                cancel(id)
                requests[id] = request
                executor.execute {
                    try {
                        val connection = request.connection
                        connection.instanceFollowRedirects = false
                        connection.connectTimeout = 30_000
                        connection.readTimeout = 130_000
                        connection.requestMethod = method
                        for ((field, header) in mapOf("apiToken" to "X-ReMe-API-Token",
                            "platformAuthorization" to "Authorization", "ifMatch" to "If-Match", "accept" to "Accept")) {
                            message.optString(field).takeIf { it.isNotEmpty() }?.let { connection.setRequestProperty(header, it) }
                        }
                        if (method == "POST") {
                            connection.doOutput = true
                            connection.setRequestProperty("Content-Type", "application/json")
                            connection.outputStream.use { it.write(message.optString("body").toByteArray(Charsets.UTF_8)) }
                        }
                        val status = connection.responseCode
                        request.stream = if (status >= 400) connection.errorStream else connection.inputStream
                        if (requests[id] !== request) connection.disconnect()
                        complete(true, JSONObject().put("status", status).put("contentType", connection.contentType.orEmpty()))
                    } catch (_: Exception) {
                        requests.remove(id, request)
                        request.connection.disconnect()
                        complete(false, JSONObject())
                    }
                }
            }
            "request.read" -> {
                val request = requests[id] ?: return complete(false, JSONObject())
                executor.execute {
                    try {
                        val bytes = ByteArray(16 * 1024)
                        val size = request.stream?.read(bytes) ?: -1
                        val chunk = if (size < 0) {
                            cancel(id)
                            JSONObject.NULL
                        } else Base64.encodeToString(bytes, 0, size, Base64.NO_WRAP)
                        complete(true, JSONObject().put("chunk", chunk))
                    } catch (_: Exception) {
                        cancel(id)
                        complete(false, JSONObject())
                    }
                }
            }
            "request.cancel" -> {
                cancel(id)
                complete(true, JSONObject())
            }
        }
    }

    private fun cancel(id: Int) {
        val request = requests.remove(id) ?: return
        executor.execute { request.connection.disconnect() }
    }

    fun close() {
        requests.keys.toList().forEach(::cancel)
        executor.shutdown()
    }
}
