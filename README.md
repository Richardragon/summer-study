# 混凝土结构损伤识别系统（6.22 运行版）

本目录集中保存 2026-06-22 时点运行系统所需的代码、页面资源、当前提示词和业务数据。系统使用千问 VLM 识别裂缝与锈蚀，再通过 OpenCV 生成和后处理二值掩膜。

## 当前功能

- 单张、多张和文件夹批量上传。
- 上传后立即识别，或按分组进入识别队列。
- 分组创建、重命名、移动和删除。
- 输出裂缝、锈蚀及其 `bbox`、`polygon` 等结构化信息。
- 生成二值掩膜和彩色叠加图。
- 执行小区域去除、孔洞填补、形态学开闭运算和连通域分析。
- 保存像素面积、面积占比、连通域、`bbox` 和质心等结果。
- 保存人工复核记录并统计识别指标。

## 目录说明

```text
6.22/
├── app.py                    Web 服务与识别、掩膜逻辑
├── requirements.txt         精简运行依赖
├── start.bat                Windows 启动入口
├── .env                     本机 API 配置，请勿外传
├── .env.example             API 配置示例
├── static/                   前端脚本与样式
├── templates/                Flask 页面模板
└── data/
    ├── active_prompt.txt     当前 VLM 提示词
    ├── vlm_crack.sqlite3     业务数据库
    ├── images/               已上传原图
    └── masks/                掩膜与叠加图
```

服务器日志、测试脚本、基准脚本、翻译工具和汇报材料不属于运行必需文件，因此未放入本目录。

## 直接启动

当前电脑可复用上级目录的 `.venv-translate` 环境，双击：

```text
start.bat
```

随后访问：`http://127.0.0.1:7860/`

启动窗口必须保持打开，关闭窗口会停止服务。

## 新电脑首次部署

在 `6.22` 目录打开 PowerShell，依次运行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

然后打开 `.env`，填写：

```dotenv
DASHSCOPE_API_KEY=你的_API_Key
DASHSCOPE_MODEL=qwen3.6-plus
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/api/v1
```

最后双击 `start.bat`。

## 数据说明

- `data/vlm_crack.sqlite3` 保存分组、图片、模型 JSON、人工复核和指标记录。
- `data/images` 与数据库图片记录对应，请勿单独改名或删除。
- `data/masks` 保存程序生成的二值掩膜和彩色叠加图。
- `data/active_prompt.txt` 是当前实际生效的提示词。
- 删除分组并选择同时删除图片时，数据库记录、原图和对应掩膜会一并删除。

## API 配置安全

`.env` 含有 API Key，只用于本机运行。分享或上传此目录前，应删除 `.env`，仅保留 `.env.example`。

