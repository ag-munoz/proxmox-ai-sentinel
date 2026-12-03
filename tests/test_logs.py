from __future__ import annotations

import asyncio

import pytest

from sentinel.collectors.logs import (
    LogCollectionError,
    LogCollector,
    SSHResult,
)


def test_compress_empty_or_no_entries() -> None:
    collector = LogCollector()
    report = collector.compress_logs(
        "-- No entries --\n",
        vmid=101,
        hostname="proxy-lxc",
    )

    assert report.vmid == 101
    assert report.hostname == "proxy-lxc"
    assert report.raw_line_count == 0
    assert report.unique_group_count == 0
    assert report.groups == []
    assert report.truncated is False
    assert report.estimated_tokens < 400
    assert "0 errores" in report.compressed_text


def test_deduplication_collapses_uuids_and_pids_but_preserves_ip_ports() -> None:
    raw_logs = "\n".join(
        [
            "2026-12-03T22:10:01+0100 media-lxc jellyfin[1420]: Error refreshing item 8a9f2b1c-3d4e-5f6a-7b8c-9d0e1f2a3b4c: Connection refused",
            "2026-12-03T22:10:15+0100 media-lxc jellyfin[1420]: Error refreshing item 1f2e3d4c-5b6a-7988-9a0b-1c2d3e4f5a6b: Connection refused",
            "2026-12-03T22:12:30+0100 media-lxc jellyfin[1588]: Error refreshing item aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee: Connection refused",
            "2026-12-03T22:11:00+0100 media-lxc caddy[901]: dial tcp 192.168.1.50:8096: connect: connection refused",
            "2026-12-03T22:11:05+0100 media-lxc caddy[901]: dial tcp 192.168.1.51:8989: connect: connection refused",
        ]
    )

    collector = LogCollector(ignore_patterns=())
    report = collector.compress_logs(raw_logs, vmid=100, hostname="media-lxc")

    assert report.raw_line_count == 5
    # 1 grupo jellyfin (x3) + 2 grupos caddy distintos por IP:puerto
    assert report.unique_group_count == 3
    assert report.groups[0].unit == "jellyfin"
    assert report.groups[0].count == 3
    assert report.groups[0].first_seen == "22:10:01"
    assert report.groups[0].last_seen == "22:12:30"
    assert "192.168.1.50:8096" in report.compressed_text
    assert "192.168.1.51:8989" in report.compressed_text
    assert report.estimated_tokens < 400


def test_token_budget_enforced_under_400_on_log_flood() -> None:
    # 100 errores completamente distintos y verbosos
    flood_lines = [
        f"2026-12-03T22:{i // 60:02d}:{i % 60:02d}+0100 runner-lxc worker-{i}[{1000 + i}]: "
        f"Unhandled fatal exception in subsystem_alpha_module_{i}_handler while processing pipeline payload"
        for i in range(100)
    ]

    collector = LogCollector(max_tokens=380, ignore_patterns=())
    report = collector.compress_logs(
        "\n".join(flood_lines),
        vmid=102,
        hostname="runner-lxc",
    )

    assert report.raw_line_count == 100
    assert report.unique_group_count == 100
    assert report.truncated is True
    assert report.estimated_tokens <= 380
    assert "patrones omitidos" in report.compressed_text


def test_ignore_patterns_filters_benign_lxc_noise() -> None:
    raw_logs = "\n".join(
        [
            "2026-12-03T22:00:01+0100 flowy-lxc systemd[1]: Failed to reset devices.list on /system.slice: Operation not permitted",
            "2026-12-03T22:01:12+0100 flowy-lxc n8n[412]: Database connection lost: ECONNRESET",
        ]
    )

    collector = LogCollector()
    report = collector.compress_logs(raw_logs, vmid=103, hostname="flowy-lxc")

    assert report.raw_line_count == 1
    assert report.unique_group_count == 1
    assert report.groups[0].unit == "n8n"


@pytest.mark.asyncio
async def test_collect_lxc_logs_direct_and_proxmox_host_modes() -> None:
    captured_cmds: list[list[str]] = []

    async def fake_executor(cmd: list[str], timeout: float) -> SSHResult:
        captured_cmds.append(cmd)
        return SSHResult(
            returncode=0,
            stdout="2026-12-03T22:20:00+0100 proxy-lxc nginx[310]: upstream timed out (110: Connection timed out)\n",
            stderr="",
        )

    # Modo 1: SSH directo al LXC
    direct_collector = LogCollector(
        ssh_user="sentinel",
        ssh_key_path="/home/sentinel/.ssh/id_ed25519",
        executor=fake_executor,
    )
    report_direct = await direct_collector.collect_lxc_logs(
        vmid=101,
        target_host="192.168.1.101",
        hostname="proxy-lxc",
    )

    assert report_direct.unique_group_count == 1
    assert "BatchMode=yes" in captured_cmds[0]
    assert "sentinel@192.168.1.101" in captured_cmds[0]
    assert captured_cmds[0][-1] == "journalctl -p err..emerg -n 100 --no-pager -o short-iso"

    # Modo 2: Salto vía host Proxmox con pct exec
    host_collector = LogCollector(
        ssh_user="sentinel",
        via_proxmox_host=True,
        executor=fake_executor,
    )
    await host_collector.collect_lxc_logs(
        vmid=101,
        target_host="192.168.1.10",
        hostname="proxy-lxc",
    )

    assert "sentinel@192.168.1.10" in captured_cmds[1]
    assert (
        captured_cmds[1][-1]
        == "pct exec 101 -- journalctl -p err..emerg -n 100 --no-pager -o short-iso"
    )


@pytest.mark.asyncio
async def test_collect_lxc_logs_raises_on_ssh_error_or_timeout() -> None:
    async def failing_executor(cmd: list[str], timeout: float) -> SSHResult:
        return SSHResult(returncode=255, stdout="", stderr="Permission denied (publickey).")

    collector_fail = LogCollector(executor=failing_executor)
    with pytest.raises(LogCollectionError, match="Permission denied"):
        await collector_fail.collect_lxc_logs(vmid=100, target_host="192.168.1.100")

    async def timeout_executor(cmd: list[str], timeout: float) -> SSHResult:
        raise asyncio.TimeoutError

    collector_timeout = LogCollector(command_timeout=1.5, executor=timeout_executor)
    with pytest.raises(LogCollectionError, match="Timeout"):
        await collector_timeout.collect_lxc_logs(vmid=100, target_host="192.168.1.100")