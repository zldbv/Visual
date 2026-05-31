# YOLO 日志网页可视化平台

这是一个轻量 FastAPI + Chart.js 项目，用于上传 YOLO/Ultralytics 训练日志，并在网页端直接可视化训练结果。

## 功能

- 支持上传一个或多个 `.log` / `.txt` / `.out` 文件
- 通过接口解析日志：`POST /api/upload`
- 网页端直接显示图表，不以表格为主
- 可视化内容：
  - Precision / Recall / mAP50 / mAP50-95 曲线
  - box_loss / cls_loss / dfl_loss 曲线
  - 类别级 mAP 对比
  - 参数量、GFLOPs、训练耗时、推理耗时
  - 多模型横向对比

## 启动方式

```bash
cd yolo_log_web_visualizer
pip install -r requirements.txt
 python -m uvicorn app.main:app --app-dir . --host 127.0.0.1 --port 8000 --reload
```

然后浏览器打开：

```text
http://127.0.0.1:8000
```

## API 调用

接口：

```text
POST /api/upload
```

form-data 字段名：

```text
files
```

curl 示例：

```bash
curl -F "files=@tgua-yolo.log" http://127.0.0.1:8000/api/upload
```

多个文件：

```bash
curl \
  -F "files=@yolo11.log" \
  -F "files=@tgua-yolo.log" \
  -F "files=@yolov9.log" \
  http://127.0.0.1:8000/api/upload
```

## 返回 JSON 结构

```json
{
  "models": [
    {
      "summary": {
        "model": "YOLO11s-tgua",
        "paramsM": 9.413574,
        "gflops": null,
        "trainHours": 6.228,
        "inferenceMs": 1.4,
        "mAP50": 0.789,
        "mAP50_95": 0.468
      },
      "epochMetrics": [],
      "classMetrics": [],
      "warnings": []
    }
  ],
  "errors": []
}
```

## 注意

如果日志里没有 GFLOPs，网页会显示 N/A。可以通过 Ultralytics 的 `model.info()` 或完整模型 summary 输出补充。
