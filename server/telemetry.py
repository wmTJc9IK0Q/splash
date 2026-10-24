"""Optional OpenTelemetry setup and low-cardinality server metrics."""

from __future__ import annotations

import os
from urllib.parse import urlsplit, urlunsplit


class Telemetry:
    """Owns optional OTel providers and exposes request/inference instrumentation."""

    def __init__(self, tracer=None, meter=None, *, trace_provider=None,
                 metric_reader=None, meter_provider=None, enabled=False):
        self.tracer = tracer
        self.meter = meter
        self.trace_provider = trace_provider
        self.metric_reader = metric_reader
        self.meter_provider = meter_provider
        self.enabled = enabled
        self._status = {}
        self._instruments = {}
        if meter is not None:
            self._setup_metrics()

    @staticmethod
    def _protocol(env, signal):
        explicit = env.get(f"OTEL_EXPORTER_OTLP_{signal.upper()}_PROTOCOL") or env.get("OTEL_EXPORTER_OTLP_PROTOCOL")
        if explicit:
            return explicit.lower()
        endpoint = env.get(f"OTEL_EXPORTER_OTLP_{signal.upper()}_ENDPOINT") or env.get("OTEL_EXPORTER_OTLP_ENDPOINT", "")
        try:
            port = urlsplit(endpoint).port
        except ValueError:
            port = None
        return "grpc" if port == 4317 else "http/protobuf"

    @classmethod
    def create_from_env(cls, env=None):
        env = os.environ if env is None else env
        default_endpoint = env.get("OTEL_EXPORTER_OTLP_ENDPOINT")
        trace_endpoint = env.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT") or default_endpoint
        metric_endpoint = env.get("OTEL_EXPORTER_OTLP_METRICS_ENDPOINT") or default_endpoint
        trace_enabled = bool(trace_endpoint) and env.get("OTEL_TRACES_EXPORTER", "otlp").lower() != "none"
        metric_enabled = bool(metric_endpoint) and env.get("OTEL_METRICS_EXPORTER", "otlp").lower() != "none"
        if not (trace_enabled or metric_enabled):
            return cls()
        try:
            from opentelemetry import metrics, trace
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor
            from opentelemetry.sdk.metrics import MeterProvider
            from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
            from opentelemetry.propagators.composite import CompositePropagator
            from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
            from opentelemetry.baggage.propagation import W3CBaggagePropagator
            from opentelemetry.propagators.b3 import B3MultiFormat
            from opentelemetry.propagators.b3 import B3SingleFormat
        except ImportError as exc:
            raise RuntimeError("OpenTelemetry is enabled but required packages are unavailable") from exc
        resource = Resource.create({"service.name": env.get("OTEL_SERVICE_NAME", "splash")})
        propagators = [TraceContextTextMapPropagator(), B3MultiFormat(), B3SingleFormat(), W3CBaggagePropagator()]
        from opentelemetry import propagate
        propagate.set_global_textmap(CompositePropagator(propagators))
        tp = mp = reader = None
        try:
            
            if trace_enabled:
                from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter as GrpcSpan
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter as HttpSpan
                provider = TracerProvider(resource=resource)
                exporter = cls._make_exporter(env, "traces", trace_endpoint,
                                              cls._protocol(env, "traces"), GrpcSpan, HttpSpan)
                provider.add_span_processor(BatchSpanProcessor(exporter))
                trace.set_tracer_provider(provider)
                tp = provider
            if metric_enabled:
                from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter as GrpcMetric
                from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter as HttpMetric
                exporter = cls._make_exporter(env, "metrics", metric_endpoint,
                                              cls._protocol(env, "metrics"), GrpcMetric, HttpMetric)
                reader = PeriodicExportingMetricReader(exporter)
                mp = MeterProvider(resource=resource, metric_readers=[reader])
                metrics.set_meter_provider(mp)
            return cls(trace.get_tracer("splash.server") if tp else None,
                       metrics.get_meter("splash.server") if mp else None,
                       trace_provider=tp, metric_reader=reader, meter_provider=mp, enabled=True)
        except Exception as exc:
            if tp:
                tp.shutdown()
            if mp:
                mp.shutdown()
            raise RuntimeError(f"Unable to initialize configured OpenTelemetry exporter: {exc}") from exc

    @staticmethod
    def _make_exporter(env, signal, endpoint, protocol, grpc_cls, http_cls):
        signal_key = signal.upper()
        headers = env.get(f"OTEL_EXPORTER_OTLP_{signal_key}_HEADERS", env.get("OTEL_EXPORTER_OTLP_HEADERS", ""))
        parsed_headers = dict(item.split("=", 1) for item in headers.split(",") if "=" in item)
        timeout = float(env.get(f"OTEL_EXPORTER_OTLP_{signal_key}_TIMEOUT", env.get("OTEL_EXPORTER_OTLP_TIMEOUT", "10")))
        kwargs = {"timeout": timeout, "headers": parsed_headers}
        specific = env.get(f"OTEL_EXPORTER_OTLP_{signal_key}_ENDPOINT")
        chosen_endpoint = specific or endpoint
        if protocol == "grpc":
            kwargs["endpoint"] = chosen_endpoint
            return grpc_cls(**kwargs)
        # OTLP HTTP's shared endpoint is a base URL; append the standard
        # signal path while preserving any configured prefix and query.
        if not specific:
            p = urlsplit(chosen_endpoint)
            path = p.path.rstrip("/") + "/v1/" + signal
            kwargs["endpoint"] = urlunsplit((p.scheme, p.netloc, path, p.query, p.fragment))
        else:
            kwargs["endpoint"] = chosen_endpoint
        return http_cls(**kwargs)

    def _setup_metrics(self):
        self._instruments["requests"] = self.meter.create_counter("splash.http.requests", unit="{request}")
        self._instruments["cache_hits"] = self.meter.create_counter("splash.cache.hits", unit="{request}")
        self._instruments["cache_misses"] = self.meter.create_counter("splash.cache.misses", unit="{request}")
        gauges = {
            "prefill_tokens_per_second": ("splash.prefill.tokens_per_second", "{token}/s"),
            "decode_tokens_per_second": ("splash.decode.tokens_per_second", "{token}/s"),
            "cache_hit_rate": ("splash.cache.hit_rate", "1"),
            "memory_current_bytes": ("splash.memory.current", "By"),
            "memory_peak_bytes": ("splash.memory.peak", "By"),
            "metal_healthy": ("splash.metal.healthy", "1"),
        }
        for key, (name, unit) in gauges.items():
            self.meter.create_observable_gauge(name, callbacks=[self._gauge_callback(key)], unit=unit)
        for phase in ("prefill", "decode"):
            self.meter.create_observable_gauge(
                "splash.model.gpu_time",
                callbacks=[self._model_gpu_callback(phase)],
                unit="ms",
            )

    def _gauge_callback(self, key):
        def callback(_options):
            value = self._metric_value(key)
            return [] if value is None else [self._observation(value)]
        return callback

    def _path_callback(self, path):
        def callback(_options):
            values = _find_path(self._status, path)
            if isinstance(values, dict):
                return [self._observation(v) for v in values.values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
            return []
        return callback

    def _model_gpu_callback(self, phase):
        def callback(_options):
            timing = _find_path(self._status, ("model_timing", phase))
            if not isinstance(timing, dict):
                return []
            return [
                self._observation(value, {"phase": phase, "kind": kind})
                for kind, value in (
                    ("last", timing.get("last_gpu_ms")),
                    ("total", timing.get("total_gpu_ms")),
                )
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            ]
        return callback

    @staticmethod
    def _observation(value, attributes=None):
        from opentelemetry.metrics import Observation
        return Observation(value, attributes or {})

    def _metric_value(self, key):
        paths = {
            "prefill_tokens_per_second": ("metrics", "prefill_tokens_per_second"),
            "decode_tokens_per_second": ("metrics", "decode_tokens_per_second"),
            "cache_hit_rate": ("cache", "hit_rate"),
            "memory_current_bytes": ("memory_actual", "current_bytes"),
            "memory_peak_bytes": ("memory_actual", "peak_bytes"),
            "metal_healthy": ("metal", "healthy"),
        }
        value = _find_path(self._status, paths[key])
        return int(value) if isinstance(value, bool) else value if isinstance(value, (int, float)) else None

    def extract_context(self, headers):
        if not self.enabled:
            return None
        from opentelemetry.propagate import get_global_textmap

        carrier = {key.lower(): value for key, value in headers.items()}
        return get_global_textmap().extract(carrier)

    def start_span(self, name, *, context=None, attributes=None, kind=None):
        if not self.tracer:
            return _NoopSpan()
        kwargs = {"context": context, "attributes": attributes or {}}
        if kind is not None:
            kwargs["kind"] = kind
        return self.tracer.start_span(name, **kwargs)

    def record_request(self, method, route, status_code):
        if self._instruments:
            self._instruments["requests"].add(1, {"http.request.method": method, "http.route": route, "http.response.status_code": status_code})

    def record_cache_outcome(self, hit):
        key = "cache_hits" if hit else "cache_misses"
        if self._instruments:
            self._instruments[key].add(1)

    def observe_status(self, status):
        self._status = status if isinstance(status, dict) else {}

    def start_status_observer(self, status_fn, interval=15.0):
        """Refresh metric gauges from the existing status contract."""
        if self.meter_provider is None:
            return
        import threading

        self._stop_observer = threading.Event()

        def observe():
            while not self._stop_observer.wait(interval):
                try:
                    self.observe_status(status_fn())
                except Exception:
                    pass

        self._observer = threading.Thread(
            target=observe, name="splash-otel-status", daemon=True
        )
        self._observer.start()


    def shutdown(self):
        stop = getattr(self, "_stop_observer", None)
        if stop is not None:
            stop.set()
            self._observer.join(timeout=2.0)
        if self.trace_provider:
            self.trace_provider.shutdown()
        if self.meter_provider:
            self.meter_provider.shutdown()


class _NoopSpan:
    def set_attribute(self, *_args, **_kwargs): pass
    def set_status(self, *_args, **_kwargs): pass
    def end(self): pass
    def __enter__(self): return self
    def __exit__(self, *_args): self.end()


def _find_path(value, path):
    for key in path:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value
