# Codex Subscription ChatClient for Microsoft Agent Framework

ChatGPT Codex subscriptionの認証情報を使ってMicrosoft Agent Framework（MAF）から
OpenAI Responses形式のCodex backendを呼び出す`ChatClient`です。

> [!IMPORTANT]
> このプロジェクトはbetaです。ChatGPT内部のexperimentalなCodex backendに依存し、
> endpoint、model、option、利用条件が変更される可能性があります。通常のOpenAI APIを
> 置き換えるものではありません。

```text
MAF Agent / Workflow
        |
        | Message, ChatOptions, tools
        v
CodexSubscriptionChatClient
        |
        | Responses API payload + ChatGPT OAuth
        v
ChatGPT Codex backend
```

会話履歴とfunction/tool loopはMAFが管理します。既定ではprovider側へ会話を保存せず、
MAFのhistoryを各リクエストへ渡します。

## 必要環境

- LinuxまたはWSL（現時点のサポート対象）
- Python 3.10以上
- Codexを利用できるChatGPTアカウント
- Codex CLIまたはSDKでChatGPTログイン済みであること

## インストール

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

直接利用する依存関係として、次をインストールします。

- `agent-framework-core`
- `agent-framework-openai`
- `openai`
- `httpx`
- `openai-codex`

`openai-codex`はOAuth tokenのrefreshに利用します。

## 実行

利用可能なCodex modelを指定します。

```bash
export CODEX_SUBSCRIPTION_MODEL="<model>"
python examples/01_subscription_chat_client.py
```

主要部分:

```python
from agent_framework import Agent
from codex_maf_adapter import CodexSubscriptionChatClient

client = CodexSubscriptionChatClient(model="<model>")
agent = Agent(
    client=client,
    instructions="You are a concise software-engineering assistant.",
    default_options={
        "store": False,
        "include": ["reasoning.encrypted_content"],
    },
)

async with agent:
    response = await agent.run("Hello")
    print(response.text)
```

streamを途中で終了する場合、adapterが返す`CodexResponseStream.aclose()`を
`await`してください。残りのSSEをdrainしてHTTP connectionを解放します。

Provider built-in toolは既定で拒否されます。実backendで確認済みのtoolを使う場合も、
constructorの`experimental_provider_tools`へtool typeを明示してください。現時点で
live確認済みなのは`web_search`と`image_generation`です。
`file_search`、hosted `mcp`、`code_interpreter`、hosted `shell`は現在の
subscription backendからHTTP 400で拒否されるため、非対応です。

## 認証

クライアントはCodexが管理する`auth.json`からChatGPT OAuth tokenとaccount IDを読みます。
access tokenの期限が近い場合は`openai-codex` SDKにrefreshを依頼します。

既定の認証ディレクトリは`~/.codex`です。`CODEX_HOME`または
`CodexOAuthCredential(codex_home=...)`で変更できます。

## 現在の設計

- OpenAI Responses形式のMAF `OpenAIChatClient`を利用
- system instructionをCodex向けのdeveloper messageへ変換
- backendが要求するstreaming transportを常に使用
- 非streaming呼び出しではSSEを最後まで収集して`ChatResponse`を返却
- MAF側で会話履歴を管理するため`STORES_BY_DEFAULT = False`

## シリアライズ

`to_dict()` / `to_json()`はmodelや接続設定を保存しますが、OAuth credential、
token、Codex home、認証用HTTP headerは保存しません。復元時に特定のcredentialを
使う場合はMAFのdependency injectionから渡します。

## 認証拒否時の再送

401または403を受けた場合はOAuth tokenをrefreshし、同じrequestを一度だけ再送します。
再送用にrequest bodyをメモリへbufferするため、大きな入力ではそのサイズ分の追加メモリを
使用します。複数requestが同じtokenで同時に拒否された場合もrefreshは一度だけ行います。

このアダプターはChatGPT内部のCodex backendに依存します。通常のOpenAI APIとは
endpoint、認証、利用枠が異なり、対応するmodelやResponses optionが変更される可能性があります。

このbackendとの接続はexperimentalです。ChatGPT subscriptionとOpenAI APIは別の
サービス・課金コンテキストであり、このアダプターはsubscriptionを通常APIのcreditへ
変換するものではありません。利用するアカウントや組織に適用される条件を確認してください。

対応済み・テスト済み・非対応・未検証の区別、security上の注意、認証やbackend変更時の
troubleshootingは[Compatibility and operational notes](docs/compatibility.md)を参照してください。
安全なログ項目と構造化eventは[Observability](docs/observability.md)を参照してください。

## 開発と検証

開発用のbuild toolも含めてinstallします。

```bash
python -m pip install -e ".[build]"
```

```bash
python -m unittest discover -s tests -v
python -m compileall -q src examples tests scripts
python -m build
python -m twine check --strict dist/*
python scripts/package_smoke.py --no-build
```

wheelとsdistをbuildし、一時的な空のvirtual environmentへwheelと依存をinstallして
公開型をimportするsmoke test:

```bash
python -m pip install ".[build]"
python scripts/package_smoke.py
```

`build` packageがない場合、scriptはinstall方法を表示して終了します。networkを使えない
環境では、あらかじめprojectと全依存のwheelを保存したdirectoryを指定できます。

```bash
python scripts/package_smoke.py --no-build --wheelhouse /path/to/wheelhouse
```

依存versionは、このrepositoryで検証しているMAF minor releaseの範囲に制限しています。
`openai-codex`はOAuth refresh APIとCLI binaryの対応を保つため、検証済みversionに固定しています。

GitHub Actionsはpull requestと`main`へのpushでPython 3.10–3.14のunit test、compile、
依存整合性、distribution metadata、隔離wheel installを検証します。`vX.Y.Z` tagでは
version一致を再確認し、検証済みwheelとsdistをGitHub Releaseへ添付します。詳細は
[Release process](docs/releasing.md)を参照してください。

### Live backend smoke（明示的なopt-in）

実backendのsmoke testは通常のtestやCIでは実行されません。model指定に加えて、
各追加probeは`--live`と`CODEX_LIVE_TEST=1`の両方による明示的な許可が必要です。

```bash
export CODEX_SUBSCRIPTION_MODEL="<model>"
python scripts/live_smoke.py --dry-run
python scripts/live_smoke.py --live
CODEX_LIVE_TEST=1 python scripts/live_tools_smoke.py --live
CODEX_LIVE_TEST=1 python scripts/live_structured_smoke.py --live
CODEX_LIVE_TEST=1 python scripts/live_capabilities_smoke.py --live
```

短い単発textとMAF historyを使うstateless 2-turnを確認します。追加probeではfunction
calling、structured output、media、provider tools、error分類も確認できます。prompt、token、request
bodyはlogせず、response本文も既定では表示しません。出力はstatus、model、集計usageに
限定されます。ローカルで本文を確認する必要がある場合だけ`--print-response`を明示できます。

CIのlive smokeは`workflow_dispatch`からのみ起動でき、`live-smoke` environmentを
使用します。repository作成後、environmentにreviewerとbranch restrictionを設定し、
base64化した`auth.json`を`CODEX_AUTH_JSON_B64` secret、modelを
`CODEX_SUBSCRIPTION_MODEL` variableとして登録してください。fork PRや通常CIからは
このjobを起動できません。

## プロジェクト運用

- リリース手順: [Release process](docs/releasing.md)
- 互換性・セキュリティ上の注意: [Compatibility and operational notes](docs/compatibility.md)
- ライセンス: [MIT](LICENSE)
