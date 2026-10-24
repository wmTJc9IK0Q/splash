"""OpenTelemetry behavior without external collectors."""

import unittest

from pathlib import Path
from unittest import mock

from server.telemetry import Telemetry


class TelemetryTests(unittest.TestCase):
    def test_disabled_by_default_and_protocol_selection(self):
        self.assertFalse(Telemetry.create_from_env({}).enabled)
        select = Telemetry._protocol
        self.assertEqual(select({}, "traces"), "http/protobuf")
        self.assertEqual(select({"OTEL_EXPORTER_OTLP_ENDPOINT": "http://collector:4317"}, "traces"), "grpc")
        self.assertEqual(select({"OTEL_EXPORTER_OTLP_ENDPOINT": "http://collector:4318"}, "traces"), "http/protobuf")
        self.assertEqual(select({"OTEL_EXPORTER_OTLP_ENDPOINT": "http://collector/path?q=x"}, "traces"), "http/protobuf")
        self.assertEqual(select({"OTEL_EXPORTER_OTLP_ENDPOINT": "http://collector:4317", "OTEL_EXPORTER_OTLP_PROTOCOL": "http/protobuf"}, "traces"), "http/protobuf")
        self.assertEqual(select({"OTEL_EXPORTER_OTLP_ENDPOINT": "http://collector:4317", "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL": "http/protobuf"}, "traces"), "http/protobuf")

    def test_http_exporter_uses_standard_otlp_signal_paths(self):
        class CapturingExporter:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        traces = Telemetry._make_exporter(
            {},
            "traces",
            "https://collector.example:4318/otlp/?tenant=alpha",
            "http/protobuf",
            None,
            CapturingExporter,
        )
        metrics = Telemetry._make_exporter(
            {},
            "metrics",
            "https://collector.example:4318",
            "http/protobuf",
            None,
            CapturingExporter,
        )
        self.assertEqual(
            traces.kwargs["endpoint"],
            "https://collector.example:4318/otlp/v1/traces?tenant=alpha",
        )
        self.assertEqual(
            metrics.kwargs["endpoint"],
            "https://collector.example:4318/v1/metrics",
        )

        specific = Telemetry._make_exporter(
            {"OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "https://collector.example/custom"},
            "traces",
            "https://collector.example:4318",
            "http/protobuf",
            None,
            CapturingExporter,
        )
        self.assertEqual(
            specific.kwargs["endpoint"], "https://collector.example/custom"
        )

    def test_hub_snapshot_download_emits_logical_download_span(self):
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        from install.hub import Repository

        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        repository = Repository(
            "owner/model", "a" * 40, {"weights.safetensors", "config.json"}
        )
        tracer = provider.get_tracer("test")
        with (
            mock.patch("opentelemetry.trace.get_tracer", return_value=tracer),
            mock.patch("install.hub.folder", return_value=Path("/cache/owner/model")),
            mock.patch(
                "huggingface_hub.hf_hub_download",
                return_value="/cache/snapshot/config.json",
            ),
            mock.patch(
                "huggingface_hub.snapshot_download",
                return_value="/cache/snapshot",
            ),
        ):
            with tracer.start_as_current_span("splash.model.prepare"):
                config = repository.file("config.json")
                files = repository.download({"weights.safetensors"})
        self.assertEqual(config, Path("/cache/snapshot/config.json"))
        self.assertEqual(
            files["weights.safetensors"], Path("/cache/snapshot/weights.safetensors")
        )
        spans = exporter.get_finished_spans()
        self.assertEqual(
            [span.name for span in spans],
            [
                "splash.hub.file.download",
                "splash.hub.download",
                "splash.model.prepare",
            ],
        )
        self.assertEqual(spans[0].parent.span_id, spans[2].context.span_id)
        self.assertEqual(spans[1].parent.span_id, spans[2].context.span_id)
        self.assertTrue(all(span.attributes == {} for span in spans))
        provider.shutdown()

    def test_extract_w3c_b3_and_baggage_context(self):
        from opentelemetry import propagate
        from opentelemetry.baggage import get_baggage
        from opentelemetry.context import get_value
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.trace import (
            SpanKind,
            get_current_span,
            set_span_in_context,
        )
        from opentelemetry.propagators.composite import CompositePropagator
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        from opentelemetry.baggage.propagation import W3CBaggagePropagator
        from opentelemetry.propagators.b3 import B3MultiFormat, B3SingleFormat
        from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        propagate.set_global_textmap(CompositePropagator([
            TraceContextTextMapPropagator(), B3MultiFormat(), B3SingleFormat(), W3CBaggagePropagator()
        ]))
        telemetry = Telemetry(provider.get_tracer("test"), trace_provider=provider, enabled=True)
        for headers, expected_id in (
            ({"Traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01", "Baggage": "tenant=alpha"}, int("4bf92f3577b34da6a3ce929d0e0e4736", 16)),
            ({"x-b3-traceid": "4bf92f3577b34da6a3ce929d0e0e4736", "x-b3-spanid": "00f067aa0ba902b7", "x-b3-sampled": "1"}, int("4bf92f3577b34da6a3ce929d0e0e4736", 16)),
            ({"b3": "4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-1"}, int("4bf92f3577b34da6a3ce929d0e0e4736", 16)),
        ):
            context = telemetry.extract_context(headers)
            parent = get_current_span(context).get_span_context()
            self.assertEqual(parent.trace_id, expected_id)
            if "baggage" in headers:
                self.assertEqual(get_baggage("tenant", context), "alpha")
            server_span = telemetry.start_span(
                "POST /v1/chat/completions",
                context=context,
                attributes={
                    "http.request.method": "POST",
                    "http.route": "/v1/chat/completions",
                },
                kind=SpanKind.SERVER,
            )
            request_context = set_span_in_context(server_span, context)
            inference_span = telemetry.start_span(
                "chat test-model",
                context=request_context,
                attributes={
                    "gen_ai.operation.name": "chat",
                    "gen_ai.provider.name": "splash",
                    "gen_ai.request.model": "test-model",
                },
                kind=SpanKind.CLIENT,
            )
            inference_span.end()
            server_span.end()
            self.assertEqual(
                inference_span.get_span_context().trace_id,
                server_span.get_span_context().trace_id,
            )
        spans = exporter.get_finished_spans()
        self.assertEqual(len({span.context.trace_id for span in spans}), 1)
        for index in range(0, len(spans), 2):
            inference, server = spans[index:index + 2]
            self.assertEqual(inference.name, "chat test-model")
            self.assertEqual(server.name, "POST /v1/chat/completions")
            self.assertEqual(
                inference.attributes["gen_ai.provider.name"], "splash"
            )
            self.assertEqual(inference.parent.span_id, server.context.span_id)
            self.assertEqual(server.parent.span_id, int("00f067aa0ba902b7", 16))
        provider.shutdown()

class TelemetryServerTests(unittest.TestCase):
    def test_http_and_gen_ai_semantic_attributes(self):
        from dev.tests.server_fixtures import Harness, FakeRuntime, chat_body
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
            InMemorySpanExporter,
        )
        from opentelemetry.trace import SpanKind

        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        telemetry = Telemetry(
            provider.get_tracer("test"),
            trace_provider=provider,
            enabled=True,
        )
        harness = Harness(FakeRuntime())
        self.addCleanup(harness.close)
        self.addCleanup(telemetry.shutdown)
        harness.server.telemetry = telemetry
        harness.backend.telemetry = telemetry

        status, _, _ = harness.request(
            "POST",
            "/v1/chat/completions",
            chat_body(
                max_tokens=12,
                seed=17,
                top_p=0.7,
                temperature=0.25,
            ),
            {"Content-Type": "application/json", "User-Agent": "test-client"},
        )
        self.assertEqual(status, 200)

        spans = {span.name: span for span in exporter.get_finished_spans()}
        http = spans["POST /v1/chat/completions"]
        inference = spans["chat test-model"]
        self.assertEqual(http.kind, SpanKind.SERVER)
        self.assertEqual(http.attributes["http.request.method"], "POST")
        self.assertEqual(http.attributes["http.route"], "/v1/chat/completions")
        self.assertEqual(http.attributes["http.response.status_code"], 200)
        self.assertEqual(http.attributes["url.scheme"], "http")
        self.assertEqual(http.attributes["network.protocol.version"], "1.1")
        self.assertIn("client.address", http.attributes)
        self.assertNotIn("user_agent.original", http.attributes)
        self.assertEqual(inference.kind, SpanKind.CLIENT)
        self.assertEqual(inference.parent.span_id, http.context.span_id)
        self.assertEqual(inference.attributes["gen_ai.operation.name"], "chat")
        self.assertEqual(inference.attributes["gen_ai.provider.name"], "splash")
        self.assertEqual(inference.attributes["gen_ai.request.model"], "test-model")
        self.assertEqual(inference.attributes["gen_ai.response.model"], "test-model")
        self.assertEqual(inference.attributes["gen_ai.request.max_tokens"], 12)
        self.assertEqual(inference.attributes["gen_ai.request.seed"], 17)
        self.assertEqual(inference.attributes["gen_ai.request.temperature"], 0.25)
        self.assertEqual(inference.attributes["gen_ai.request.top_p"], 0.7)
        self.assertIn("gen_ai.usage.input_tokens", inference.attributes)
        self.assertIn("gen_ai.usage.output_tokens", inference.attributes)
        self.assertIn("gen_ai.response.finish_reasons", inference.attributes)
        self.assertNotIn("gen_ai.input.messages", inference.attributes)
        self.assertNotIn("prompt", str(inference.attributes).lower())
        provider.shutdown()

    def test_cache_read_tokens_cover_prefix_and_deduplicated_kv(self):
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
            InMemorySpanExporter,
        )
        from server.backend import (
            CacheInfo,
            Job,
            NativeResult,
            _finish_inference_span,
        )
        from server.protocol import SamplingParameters

        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracer = provider.get_tracer("test")

        def job(name, cache):
            value = Job(
                request_id=1,
                prompt_tokens=[1, 2],
                max_new_tokens=16,
                seed=0,
                sampling=SamplingParameters(),
                deadline=0,
                cache=cache,
            )
            value.inference_span = tracer.start_span(name)
            return value

        matched = job("matched-prefix-and-dedup", CacheInfo("hit", 7))
        _finish_inference_span(
            matched,
            result=NativeResult(
                reason="stop",
                prompt_tokens=20,
                completion_tokens=4,
                start_to_first_token_ms=1,
                first_token_to_done_ms=2,
                request_wall_ms=3,
                cache=CacheInfo("hit", 7, 0, 3),
            ),
        )
        cancelled = job("cancelled-prefix-only", CacheInfo("hit", 6))
        _finish_inference_span(
            cancelled,
            result=NativeResult(
                reason="cancelled",
                prompt_tokens=20,
                completion_tokens=0,
                start_to_first_token_ms=0,
                first_token_to_done_ms=0,
                request_wall_ms=1,
                cache=CacheInfo("hit", 6, 0, 4),
            ),
        )
        failed = job("failed-prefix-only", CacheInfo("hit", 5))
        _finish_inference_span(failed, error=RuntimeError("failed"))

        spans = {span.name: span for span in exporter.get_finished_spans()}
        complete = spans["matched-prefix-and-dedup"].attributes
        self.assertEqual(complete["gen_ai.usage.input_tokens"], 20)
        self.assertEqual(complete["gen_ai.usage.cache_read.input_tokens"], 10)
        self.assertEqual(complete["splash.cache.matched_prefix_tokens"], 7)
        self.assertEqual(complete["splash.cache.deduplicated_tokens"], 3)

        for name, expected_prefix in (
            ("cancelled-prefix-only", 6),
            ("failed-prefix-only", 5),
        ):
            with self.subTest(span=name):
                attributes = spans[name].attributes
                self.assertEqual(
                    attributes["gen_ai.usage.cache_read.input_tokens"],
                    expected_prefix,
                )
                self.assertEqual(
                    attributes["splash.cache.matched_prefix_tokens"],
                    expected_prefix,
                )
                self.assertNotIn("splash.cache.deduplicated_tokens", attributes)
        self.assertNotIn(
            "gen_ai.usage.input_tokens",
            spans["failed-prefix-only"].attributes,
        )
        provider.shutdown()

    def test_status_and_result_metrics_in_memory(self):
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.export import InMemoryMetricReader
        reader = InMemoryMetricReader()
        provider = MeterProvider(metric_readers=[reader])
        telemetry = Telemetry(meter=provider.get_meter("test"), meter_provider=provider, enabled=True)
        telemetry.observe_status({
            "metrics": {"prefill_tokens_per_second": 12, "decode_tokens_per_second": 8},
            "cache": {"hit_rate": 0.5},
            "memory_actual": {"current_bytes": 100, "peak_bytes": 150},
            "metal": {"healthy": True},
            "model_timing": {"prefill": {"total_gpu_ms": 5}, "decode": {"total_gpu_ms": 7}},
        })
        telemetry.record_request("POST", "/v1/completions", 200)
        telemetry.record_cache_outcome(True)
        telemetry.record_cache_outcome(False)
        data = reader.get_metrics_data()
        values = {metric.name: [point.value for point in metric.data.data_points]
                  for resource_metrics in data.resource_metrics
                  for scope in resource_metrics.scope_metrics
                  for metric in scope.metrics}
        self.assertEqual(values["splash.prefill.tokens_per_second"], [12])
        self.assertEqual(values["splash.decode.tokens_per_second"], [8])
        self.assertEqual(values["splash.cache.hit_rate"], [0.5])
        self.assertEqual(values["splash.memory.current"], [100])
        self.assertEqual(values["splash.memory.peak"], [150])
        self.assertEqual(values["splash.metal.healthy"], [1])
        self.assertEqual(values["splash.http.requests"][0], 1)
        self.assertEqual(values["splash.cache.hits"][0], 1)
        self.assertEqual(values["splash.cache.misses"][0], 1)
        provider.shutdown()


if __name__ == "__main__":
    unittest.main()
