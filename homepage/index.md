---
layout: home
title: Overview
---

Serverless platforms have typically kept idle execution environments warm for a fixed window, trading memory for latency. We predict, per function, whether a warm environment will be reused soon, so the keep-alive decision can follow each function's own invocation pattern.

Models are trained and evaluated on production traces from [Azure Functions 2019](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsDataset2019.md) and [Huawei Public Cloud 2025](https://github.com/sir-lab/data-release/blob/main/README_data_release_2025.md), and compared in a trace-driven simulation against a fixed 10-minute keep-alive and the hybrid histogram policy.
