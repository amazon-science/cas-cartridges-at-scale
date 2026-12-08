# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Serving trained cartridges with vLLM.

`cartridges.serve.vllm_cartridge_connector.CartridgeKVConnector` is a vLLM KV connector that attaches a
cartridge file (named in each request's `kv_transfer_params`) as the KV prefix of the request. It is
loaded INTO vLLM by module path (`--kv-transfer-config`), so this package `__init__` imports nothing:
importing `cartridges.serve` must not require vLLM. The README (step 4) has the `vllm serve` command.
"""
