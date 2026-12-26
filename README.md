# Bit AI

独自AIサービスの開発基盤です。現在のチャット応答はフロントエンド内のデモ処理であり、外部AIモデル・推論APIには接続しません。AIモジュールは、将来の独自モデル実装に向けた設定とインターフェースのみを提供します。

## 構成

- `backend/`: FastAPI、ヘルスチェック、設定・ログ・エラー処理、AIモジュールの契約とテスト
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

Tokenizer は `backend/app/ai/tokenizer.py` に実装した文字単位方式です。自分で用意した文章のみから語彙を作り、語彙サイズには PAD/UNK/BOS/EOS の4トークンも含まれます。未知の文字は UNK に変換されます。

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

バックエンドとAIモジュールのテスト:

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

チャット画面の返信はローカルのデモ応答です。外部APIへ送信する処理や、学習済みモデルの読み込みはありません。AIモデルの実装・学習を追加する場合は、独自データ、独自設計のモデル、およびそのテストを別途用意してください。
