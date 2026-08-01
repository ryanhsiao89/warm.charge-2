# warm.charge-2

`warm.charge-2` 是一個以 Streamlit 與 Google Gemini API 建置的 AI 自我照顧教練。

## 隱私設計

- 不使用 Google Sheets。
- 不使用 Google 服務帳號。
- 不將使用者代號或對話內容寫入本程式管理的外部資料庫。
- Gemini API Key 只暫存在當次 Streamlit session，不會寫入下載檔。
- 對話內容會送至 Google Gemini API 產生回應。
- 使用者可自行下載 JSON 紀錄，日後再上傳延續對話。

## 專案檔案

- `app.py`：Streamlit 主程式。
- `requirements.txt`：部署所需 Python 套件。

## 部署至 Streamlit Community Cloud

### 1. 建立 GitHub repository

在 GitHub 的 **Create a new repository** 畫面設定：

- Owner：`ryanhsiao89`
- Repository name：`warm.charge-2`
- Description：`以 Gemini 與 Streamlit 建置、不使用後台對話紀錄的 AI 自我照顧教練。`
- Visibility：`Public`
- Add README：`Off`
- Add `.gitignore`：`No .gitignore`
- Add license：`No license`

按下 **Create repository**。

### 2. 上傳專案檔案

1. 在新 repository 頁面點選 **uploading an existing file**，或 **Add file → Upload files**。
2. 上傳 `app.py`、`requirements.txt`、`README.md`、`.gitignore` 四個檔案。檔案必須直接位於 repository 根目錄，不要多包一層資料夾。
3. Commit message 可填：`Initial commit: warm.charge-2 without backend logging`
4. 選擇 **Commit directly to the main branch**，按下 **Commit changes**。

### 3. 部署 Streamlit App

1. 前往 `https://share.streamlit.io`，點選 **Create app**。
2. 選擇 **Yup, I have an app**。
3. Repository：`ryanhsiao89/warm.charge-2`
4. Branch：`main`
5. Main file path：`app.py`
6. App URL 建議填：`warm-charge-2`
7. 本版本不需要設定 Secrets；直接按下 **Deploy**。
8. 完成部署後，由每位使用者在側邊欄輸入自己的 Gemini API Key。

本版本不需要設定 Streamlit secrets。
