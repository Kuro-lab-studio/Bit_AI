# Cloudflare 自動デプロイ

このリポジトリの `main` に `index.html` または `cloudflare/` の変更が入ると、GitHub Actions がテスト後に Cloudflare Worker `kuro-ai-chat-api` を自動デプロイします。Pull Request ではテストだけを実行し、本番にはデプロイしません。

## 最初に1回だけ行う設定

GitHub のリポジトリで **Settings → Secrets and variables → Actions → New repository secret** を開き、次の2つを登録してください。

| Name | Value |
| --- | --- |
| `CLOUDFLARE_ACCOUNT_ID` | Cloudflare アカウント ID |
| `CLOUDFLARE_API_TOKEN` | Cloudflare API トークン |

Cloudflare API トークンは、Cloudflare ダッシュボードの Account API Tokens から作成します。テンプレート **Edit Cloudflare Workers** を使い、対象アカウントだけに範囲を限定してください。トークンをソースコード、Issue、Pull Request、チャットに貼らないでください。

## デプロイ時に維持するもの

- 既存の Workers AI と D1 のバインディングを同じ名前で設定します。
- `secret_text` バインディングは値を読み出さずに維持します（`GROQ_API_KEY` を含みます）。
- アップロードしたHTMLは Worker の Assets として同じバージョンにまとめます。
- 既存のカスタムドメインと Cron Trigger はバージョンのデプロイとは別の設定なので変更しません。

## 手動実行

GitHub の **Actions → Cloudflare deploy → Run workflow** からも実行できます。失敗した場合は同じ実行画面のログで原因を確認できます。
