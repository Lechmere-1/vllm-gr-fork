# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Scoped GR bindings for the upstream vLLM gRPC server lifecycle."""

import asyncio
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace

from google.protobuf import descriptor_pool

from vllm_gr.entrypoints.beam_search.client import drain_async_cleanup

from .generated import vllm_engine_pb2 as pb
from .generated import vllm_engine_pb2_grpc as rpc
from .serving import BeamVllmEngineServicer


@contextmanager
def patch_grpc_server(*, admin_host: str = "127.0.0.1", admin_port: int | None = None):
    """Replace protocol/servicer references only while upstream serving runs.

    The CLI owns one server per process. Upstream retains engine construction,
    listener options, health, statistics, signals and shutdown ordering.
    """
    from grpc_health.v1 import health_pb2
    from grpc_reflection.v1alpha import reflection, reflection_pb2
    from vllm.entrypoints.launchers import grpc_server as upstream

    # Reflection must describe our extended schema, not the original schema
    # imported into the default pool by the upstream runtime dependencies.
    pool = descriptor_pool.DescriptorPool()

    def add_file(file):
        for dependency in file.dependencies:
            add_file(dependency)
        pool.AddSerializedFile(file.serialized_pb)

    for file in (pb.DESCRIPTOR, health_pb2.DESCRIPTOR, reflection_pb2.DESCRIPTOR):
        add_file(file)

    with ExitStack() as stack:
        shutdown_deadline: float | None = None
        cleanup_waits: set[asyncio.Timeout] = set()

        async def drain_before_deadline() -> None:
            if shutdown_deadline is None or shutdown_deadline <= asyncio.get_running_loop().time():
                return
            timeout = asyncio.timeout_at(shutdown_deadline)
            try:
                async with timeout:
                    cleanup_waits.add(timeout)
                    await drain_async_cleanup()
            except TimeoutError:
                if not timeout.expired():
                    raise
            finally:
                cleanup_waits.discard(timeout)

        def replace(target, name, value):
            original = getattr(target, name)
            stack.callback(setattr, target, name, original)
            setattr(target, name, value)

        def register(servicer, server):
            stop = server.stop
            admin = None
            if admin_port is not None:
                from vllm_gr.entrypoints.serve.management import AdminServer

                admin = AdminServer(
                    servicer.engine,
                    admin_port,
                    admin_host,
                )
                start = server.start

                async def start_with_control():
                    try:
                        await admin.start()
                        await start()
                    except BaseException:
                        await admin.stop()
                        raise

                replace(server, "start", start_with_control)

            async def stop_and_drain(grace):
                try:
                    return await stop(grace)
                finally:
                    try:
                        if admin is not None:
                            await admin.stop()
                    finally:
                        await drain_before_deadline()

            def stop_with_deadline(grace):
                nonlocal shutdown_deadline
                now = asyncio.get_running_loop().time()
                if grace is None:
                    # Upstream's force-stop must also end any pending GR drain.
                    shutdown_deadline = now
                    for timeout in cleanup_waits:
                        if not timeout.expired():
                            timeout.reschedule(now)
                elif shutdown_deadline is None:
                    # Set the budget when upstream calls stop(), before it
                    # schedules the listener and in-flight request waiters.
                    shutdown_deadline = now + grace
                return stop_and_drain(grace)

            replace(server, "stop", stop_with_deadline)
            rpc.add_VllmEngineServicer_to_server(servicer, server)

        def enable_reflection(service_names, server):
            reflection.enable_server_reflection(service_names, server, pool=pool)

        wait_for_requests = upstream._wait_for_requests

        async def wait_for_requests_and_cleanup(rpcs, engine, inflight):
            await wait_for_requests(rpcs, engine, inflight)
            await drain_before_deadline()

        replace(upstream, "_wait_for_requests", wait_for_requests_and_cleanup)
        replace(upstream, "vllm_engine_pb2", pb)
        replace(
            upstream,
            "vllm_engine_pb2_grpc",
            SimpleNamespace(
                add_VllmEngineServicer_to_server=register,
            ),
        )
        replace(upstream, "VllmEngineServicer", BeamVllmEngineServicer)
        replace(
            upstream,
            "reflection",
            SimpleNamespace(
                SERVICE_NAME=reflection.SERVICE_NAME,
                enable_server_reflection=enable_reflection,
            ),
        )
        yield upstream
