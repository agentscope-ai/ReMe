package io.agentscope.reme.studio

import android.Manifest
import android.annotation.SuppressLint
import android.content.pm.PackageManager
import android.location.LocationManager
import android.os.CancellationSignal
import android.os.Handler
import android.os.Looper
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.location.LocationManagerCompat
import androidx.lifecycle.Lifecycle
import org.json.JSONObject
import java.time.Instant

/** One foreground, approximate location request from the trusted Studio page. */
internal class StudioLocation(private val activity: ComponentActivity) {
    private val handler = Handler(Looper.getMainLooper())
    private var pending: ((Boolean, JSONObject) -> Unit)? = null
    private var cancellation: CancellationSignal? = null
    private var permissionPending = false
    private val timeout = Runnable { cancel() }
    private val permission = activity.registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        permissionPending = false
        if (pending != null) {
            if (granted) locate() else finish(false, JSONObject().put("denied", true))
        }
    }

    fun request(prompt: Boolean, reply: (Boolean, JSONObject) -> Unit) {
        if (pending != null || permissionPending ||
            !activity.lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)) {
            reply(false, JSONObject())
            return
        }
        pending = reply
        if (granted()) locate()
        else if (prompt) {
            permissionPending = true
            permission.launch(Manifest.permission.ACCESS_COARSE_LOCATION)
        } else finish(false, JSONObject().put("denied", true))
    }

    private fun granted() =
        activity.checkSelfPermission(Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED

    @SuppressLint("MissingPermission")
    private fun locate() {
        if (!granted()) {
            finish(false, JSONObject().put("denied", true))
            return
        }
        val manager = activity.getSystemService(LocationManager::class.java)
        val provider = listOf("fused", LocationManager.NETWORK_PROVIDER)
            .firstOrNull { LocationManagerCompat.hasProvider(manager, it) && manager.isProviderEnabled(it) }
        if (provider == null) {
            finish(false)
            return
        }
        val signal = CancellationSignal()
        cancellation = signal
        handler.postDelayed(timeout, 12_000)
        try {
            LocationManagerCompat.getCurrentLocation(manager, provider, signal, activity.mainExecutor) { location ->
                if (cancellation !== signal) return@getCurrentLocation
                if (location == null) finish(false)
                else {
                    val fix = JSONObject()
                        .put("latitude", location.latitude)
                        .put("longitude", location.longitude)
                        .put("accuracy_m", if (location.hasAccuracy()) location.accuracy else JSONObject.NULL)
                        .put("captured_at", Instant.ofEpochMilli(location.time).toString())
                    finish(true, JSONObject().put("fix", fix))
                }
            }
        } catch (_: SecurityException) {
            finish(false, JSONObject().put("denied", true))
        } catch (_: IllegalArgumentException) {
            finish(false)
        }
    }

    fun cancel() = finish(false)

    private fun finish(success: Boolean, payload: JSONObject = JSONObject()) {
        val reply = pending
        pending = null
        val signal = cancellation
        cancellation = null
        handler.removeCallbacks(timeout)
        signal?.cancel()
        reply?.invoke(success, payload)
    }
}
