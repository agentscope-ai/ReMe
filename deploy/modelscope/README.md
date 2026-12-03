---
title: ReMe Studio
sdk: docker
app_port: 7860
license: apache-2.0
---

# ReMe Studio

点击创空间的「复制」，选择非公开和免费 CPU。在副本的密钥中添加 `LLM_API_KEY` 并重启，即可打开自己的工作区。Docker 镜像使用华为云 PyPI 源构建。工作区保存在 `/mnt/workspace/reme-data`。

如平台未提供可识别的空间标识，可在副本变量中将 `STUDIO_ID` 设为该副本的 `所有者/空间名`，再重启。

客户端使用魔搭提供的 API 地址及有权访问副本的魔搭令牌。若设置了 `REME_API_TOKEN`，还需要提供该实例令牌。
