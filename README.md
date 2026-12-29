# Bit AI

独自AIサービスの開発基盤です。チャットAPIはCloudflare Workers AIを既定の推論プロバイダーとして利用し、Groqまたは将来自作Transformerへ切り替えられる構成です。バックエンドには、独自Tokenizerとランダム初期化する独自Transformer、ユーザーが用意したテキストでの学習基盤を実装しています。外部モデルの重みは自作AIへ読み込みません。

## 構成

- `backend/`: FastAPI、ヘルスチェック、設定・ログ・エラー処理、独自AIモジュールとテスト
- `frontend/`: Next.js / TypeScript のレスポンシブなチャット画面と基本テスト

## 必要環境

- Python 3.11 以上
- Node.js 20.9 以上、npm

## バックエンド

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

API は `http://127.0.0.1:8000`、ヘルスチェックは `http://127.0.0.1:8000/api/v1/health` です。`BIT_AI_LOG_LEVEL` でログレベル、`BIT_AI_CORS_ORIGINS` で許可するフロントエンドオリジン（カンマ区切り）を設定できます。既定の CORS オリジンは `http://localhost:3000` です。

### 独自Tokenizer

Tokenizer は `backend/app/ai/tokenizer.py` に実装した文字単位方式です。自分で用意した文章のみから語彙を作り、語彙サイズには PAD/UNK/BOS/EOS の4トークンも含まれます。未知の文字は UNK に変換されます。Unicodeは正規化せずコードポイントのまま保持するため、結合文字や複数コードポイントの絵文字も入力と同じ文字列に復元します。語彙の保存先ディレクトリは自動作成され、読み込み時にはUTF-8/JSON形式・特殊トークン・重複・文字単位形式・サイズ上限を検証します。

```python
from app.ai.tokenizer import BitTokenizer

tokenizer = BitTokenizer(vocab_size=512).fit(
    ["こんにちは、Bit AI!", "独自の文章から語彙を学習します。"]
)
token_ids = tokenizer.encode("こんにちは", add_special_tokens=True)
text = tokenizer.decode(token_ids, skip_special_tokens=True)

tokenizer.save_vocabulary("bit_ai_vocabulary.json")
restored = BitTokenizer.load_vocabulary("bit_ai_vocabulary.json")
assert restored.decode(restored.encode("こんにちは")) == "こんにちは"
```

`fit` は指定した文章から語彙を再構築します。学習済み語彙の同梱・流用はありません。将来のBPE移行に備え、分割処理を `_tokenize` に分離し、語彙ファイルには形式バージョンと方式を記録しています。

## Transformer設計

承認済み設計に基づき、`backend/app/ai/model.py` にTransformerを実装しています。以下の構成で、外部モデルの重みを読み込まず、初期化時に各層の重みを新たに生成します。

1. 入力ID `[batch, sequence]` を Token Embedding で `[batch, sequence, hidden_size]` に変換。
2. 学習可能な Positional Embedding を加算し、最大長を `max_sequence_length` で制限。
3. Pre-LayerNorm 構成の各ブロックで、Causal Multi-Head Self-Attention と Feed Forward Network をそれぞれ残差接続。Attention は Q/K/V を `num_heads` に分割し、`hidden_size` が `num_heads` で割り切れることを設定時に検証。
4. Attention の未来位置（key position > query position）をマスクし、各位置が未来のトークンを参照できないようにする。
5. Feed Forward Network は `hidden_size → intermediate_size → hidden_size`、活性化は GELU、各ブロックに設定可能な Dropout を適用。
6. 最終 Layer Normalization と Language Model Head で `[batch, sequence, vocab_size]` の logits を出力。各モデル構築時に重みをランダム初期化し、外部重みを読み込まない。

`BitAIConfig.from_tokenizer(tokenizer)` は語彙数から設定を作成し、`validate_tokenizer(tokenizer)` はモデル設定とTokenizerの語彙サイズ不一致を拒否します。デフォルトの `intermediate_size` は `4 * hidden_size`、Dropout は `0.1` です。

### Transformerテスト内容

- CPUで `[batch, sequence] → [batch, sequence, vocab_size]` の形状と最大長境界をテスト。
- Embedding の出力形状、位置埋め込み、各Attention Headの形状をテスト。
- Causal mask の上三角が遮断され、未来トークンの変更が過去位置の出力に影響しないことをテスト。
- 順方向計算の有限値、逆伝播、全パラメータの勾配が存在し有限であることをテスト。
- パラメータがランダム初期化され、別モデル間で独立していることをテスト。

Tokenizerとモデルを作成するときは同じTokenizerを渡し、語彙サイズの不一致を構築時に拒否します。`BitAIConfig.from_tokenizer(tokenizer)` で設定を作成できます。学習ループは次節の学習モジュールで実行できますが、チャットAPIへの推論接続は未実装です。

## 独自テキストで学習

学習コードは `backend/app/ai/train.py`、Datasetは `backend/app/ai/dataset.py`、チェックポイント処理は `backend/app/ai/checkpoint.py` にあります。ローカルのUTF-8テキストファイル（1行1文）またはPython文字列のIterableだけを読み込み、データの外部送信はしません。Tokenizerは入力テキストから新規作成し、モデルはランダム初期化します。系列はBOS/EOSで区切り、固定長にpaddingします。padding位置はCrossEntropyLossから除外します。

`backend/` ディレクトリで、事前に自分で作成した `my_own_text.txt` を使って小規模に実行します:

```python
import logging
from pathlib import Path

from app.ai.config import BitAIConfig
from app.ai.train import TrainingConfig, train_model

logging.basicConfig(level=logging.INFO)

result = train_model(
    BitAIConfig(
        vocab_size=256,
        hidden_size=32,
        num_layers=2,
        num_heads=4,
        max_sequence_length=32,
    ),
    Path("my_own_text.txt"),
    training_config=TrainingConfig(
        learning_rate=3e-4,
        batch_size=2,
        epochs=1,
        sequence_length=16,
    ),
    checkpoint_directory=Path("checkpoints/bit_ai"),
)
print(result.history[-1].mean_loss)
```

学習率・バッチサイズ・エポック数・系列長を `TrainingConfig` で指定できます。チェックポイントにはモデル設定・重み・AdamW状態・epoch/step・loss履歴・乱数状態と `tokenizer.json` を保存します。途中から再開する場合は、同じ学習データを指定して `train_model(None, Path("my_own_text.txt"), training_config=TrainingConfig(epochs=3, sequence_length=16, batch_size=2), resume_from=Path("checkpoints/bit_ai"))` のように呼びます。再開時の `epochs` は追加数ではなく、到達したい累計epoch数です。保存先の重みはPyTorchの制限付き `weights_only` 読み込みで復元します。

学習ループ・チェックポイントの小規模CPUテストを含む全テストは、`backend/` で次のように実行します:

```powershell
python -m pytest
```

## フロントエンド

別のターミナルで実行します:

```powershell
cd frontend
npm install
npm run dev
```

チャット画面は `http://localhost:3000` で開きます。フロントエンドのテストと本番ビルド:

```powershell
npm test
npm run build
```

チャット画面はバックエンドの `POST /api/v1/chat` に接続します。学習処理は引き続き開発用のPythonモジュールから実行します。Cloudflare Workers AIとGroqは外部推論先として追加されました。Tokenizer・Transformer・学習・チェックポイントの各モジュールは維持されます。


## AIプロバイダーとチャットAPI

チャットAPIは `POST /api/v1/chat` です。フロントエンドは `NEXT_PUBLIC_API_URL`（`/api/v1` までを含むURL）に接続します。ローカル開発では `frontend/.env.example` を参考に `frontend/.env.local` を作成してください。

バックエンドの `backend/.env.example` を参考に、実行環境へ次の環境変数を設定します。

- `AI_PROVIDER=cloudflare`: Cloudflare Workers AIを使用します（既定）。
- `CLOUDFLARE_ACCOUNT_ID`: CloudflareアカウントID。
- `CLOUDFLARE_API_TOKEN`: Workers AI用APIトークン。バックエンド環境にのみ設定し、Gitへ登録しません。
- `CLOUDFLARE_AI_MODEL=@cf/zai-org/glm-4.7-flash`: 既定の多言語テキスト生成モデル。変更可能です。
- `CLOUDFLARE_AI_TIMEOUT_SECONDS=60`: 上流APIのタイムアウト（1〜120秒）。

Cloudflare DashboardのWorkers AIページから「Use REST API」→「Create a Workers AI API Token」を選び、APIトークンを作成してください。自分でカスタムトークンを作る場合は、Workers AIのReadとEdit権限を付けてください。Account IDとトークンはバックエンドの環境変数に設定します。トークンをフロントエンド変数やGitHubへ登録しないでください。

Groqも代替プロバイダーとして残しています。切り替える場合は `AI_PROVIDER=groq` とし、`GROQ_API_KEY`、`GROQ_MODEL`、`GROQ_TIMEOUT_SECONDS` を設定します。バックエンドディレクトリで `python -m pip install -r requirements.txt` を実行してからAPIを起動してください。資格情報が未設定でもヘルスチェックは動きますが、チャットは設定エラーを返します。テストは外部APIを呼び出さず、プロバイダーをモックして実行します。

### 自作AIへの切り替え

将来、チェックポイント読み込みと自作モデルの推論実装が完成したら、バックエンドの `AI_PROVIDER=bit_ai` に切り替えます。Tokenizer、Transformer、Dataset、Training、Checkpointの既存モジュールは独立して残しています。現在の `BitAIProvider` は未実装を明示する状態であり、まだ自作モデルから回答を生成しません。切り替え時にCloudflareやGroqへ自動フォールバックすることもありません。

### リクエスト形式

```json
{
  "message": "こんにちは",
  "history": [
    {"role": "user", "content": "前の質問"},
    {"role": "assistant", "content": "前の回答"}
  ]
}
```

履歴は最大20件、各メッセージは最大4,000文字、会話全体は最大12,000文字です。さらに、同一クライアントからのチャットAPI呼び出しはプロセスごとに1分あたり20回までに制限します。この簡易制限はインスタンス間で共有されないため、複数インスタンスへ拡張する場合はRedis等の共有ストアを使う制限方式へ置き換えてください。クライアントから `system` ロールを送ることはできません。応答には `reply`、`provider`、`model` が含まれます。


## 公開チャットAPI（匿名一時セッション + Cloudflare D1）

公開チャットはCloudflare Worker `kuro-ai-chat-api`（`https://bitkun.cc.cd`）とD1データベース `ai-chat-history` を使用します。Supabase認証やアカウント登録は必要ありません。

### セッションとデータ保持
- ページを開くたびにWorkerが暗号学的にランダムな匿名トークンを発行します。トークン本体はタブの `sessionStorage` に置き、D1にはSHA-256ハッシュだけを保存します。
- タブごとに別セッションを作成します。セッションの所有者IDはランダムに生成し、氏名・メールアドレス・アカウント情報は収集しません。
- 会話データは既存の `users` / `conversations` / `messages` テーブルに保存し、`guest_sessions` で匿名セッションと有効期限を管理します。
- ページ終了時は `sendBeacon` で削除を要求します。ブラウザ終了時の通信は保証されないため、最終操作から30分で失効し、5分ごとのCronで期限切れデータを削除します。アクティブなタブは10分ごとに有効期限を更新します。
- ページの再読み込みでも新しいセッションを作成します。ブラウザの強制終了などで終了通知が届かない場合も、期限切れ削除が残ります。

### AIに送信する履歴
ブラウザから会話履歴を送信しません。WorkerがD1から同一セッション・同一チャットの直近6メッセージを取得し、最新の質問と合わせてAIへ送信します。D1にはアクティブなセッション中の会話を保存し、1チャット最大200メッセージを保持します。直近6メッセージより古い会話の自動要約は、現段階ではまだ行いません。

### D1マイグレーション
既存の `ai-chat-history` データベースに匿名セッション管理テーブルを追加します。

```sh
npx wrangler d1 migrations apply ai-chat-history --remote --config cloudflare/wrangler.d1.toml
```

`cloudflare/wrangler.d1.toml` はD1マイグレーション専用の設定です。Worker本体のデプロイ設定（既存の `AI` / `ASSETS` バインディング）はCloudflare側で維持します。WorkerにはD1バインディング `DB` とCron Trigger `*/5 * * * *` を設定します。

### API
- `POST /v1/session`: 匿名セッションを作成
- `POST /v1/session/heartbeat`: セッションの有効期限を更新
- `POST /v1/session/close`: タブ終了時の削除要求
- `GET /v1/conversations`: 現在のセッションのチャット一覧
- `POST /v1/conversations`: チャットを作成
- `GET /v1/conversations/:id`: チャット履歴を取得
- `DELETE /v1/conversations/:id`: チャットを削除
- `POST /v1/chat`: D1から直近履歴を読み込み、回答を生成・保存
- `GET /health`: APIとD1バインディングのヘルスチェック

## 利用者向けチャット画面

リポジトリ直下の `index.html` を利用者画面の原本として使用します。Next.jsのトップページ (`/`) は `frontend/public/bit-ai.html` を全画面表示します。`npm run dev` と `npm run build` の前処理で原本を公開用フォルダーへ同期するため、画面を変更するときはルートの `index.html` を編集してください。

利用者画面は `https://bitkun.cc.cd/v1/chat` に接続します。ブラウザー内の会話履歴は開いている間だけメモリーに保持し、ブラウザーを閉じたりページを離れたりすると消去します。会話内容を `localStorage` やサーバー上のデータベースへ保存しません。

## 回答モード

チャット画面の「回答モード」から、回答スタイルを切り替えられます。自動モードを含む24種類を用意し、自動以外は最大3種類まで組み合わせられます。

- 基本8モード: 通常、高速、思考、調査、文章作成、要約、分析、計画
- 専門9モード: 学習、開発、創作、ビジネス、数学、翻訳、データ分析、プレゼン、相談
- 高度6モード: 複数視点、批判的検証、戦略、シミュレーション、深掘り、アイデア発散
- 自動モード: AIが依頼と直近の会話を分類し、上記のモードから1〜2種類を選択

フロントエンドは /v1/chat に modes 配列を送信します。JSON例: {"conversationId":"既存の会話ID","message":"複数の視点から検討して","modes":["perspectives","critical"]}

Cloudflare Worker はモードIDを許可リストで検証し、サーバー側で定義した指示だけをシステムプロンプトへ追加します。未指定の古いクライアントは auto として扱います。未知のモード、自動モードとの併用、4種類以上の指定は400エラーになります。

自動モードでは Workers AI を使って依頼の種類を分類し、選択したモードを実際の回答プロンプトへ適用します。分類器を利用できない場合はWorker内のルールベース判定へフォールバックします。応答には利用者が指定した modes に加えて、実際に適用した resolvedModes と autoSelected が含まれます。推論モデル自体を切り替える機能ではなく、既定のCloudflare Workers AIと設定済みのGroqフォールバックをそのまま利用します。

Cloudflare Worker のモード判定ロジックは Node.js 組み込みテストで確認できます: `node --test cloudflare/mode-routing.test.mjs`。
