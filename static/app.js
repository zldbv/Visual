const fileInput = document.getElementById("fileInput");
const pickBtn = document.getElementById("pickBtn");
const uploadBtn = document.getElementById("uploadBtn");
const dropZone = document.getElementById("dropZone");
const fileList = document.getElementById("fileList");
const statusBox = document.getElementById("status");
const dashboard = document.getElementById("dashboard");
const summaryCards = document.getElementById("summaryCards");
const modelPanels = document.getElementById("modelPanels");
const comparePanel = document.getElementById("comparePanel");
const clearBtn = document.getElementById("clearBtn");
const template = document.getElementById("modelPanelTemplate");

let selectedFiles = [];
let currentModels = [];   // 保存当前页面已经解析过的模型，避免第二次上传覆盖第一次结果
const charts = [];

// 浅色模式调优：强制指定深 slate 色字体，提升小文本和网格线清晰度
Chart.defaults.color = "#334155";
Chart.defaults.borderColor = "#e2e8f0";
Chart.defaults.font.family = "'Inter', system-ui, sans-serif";
Chart.defaults.font.size = 11;

// 调色盘
const palette = {
  primary: "#4f46e5",
  primaryLight: "#6366f1",
  success: "#10b981",
  successLight: "#059669",
  cyan: "#0891b2",
  amber: "#d97706",
  rose: "#e11d48"
};

function destroyCharts() {
  while (charts.length) charts.pop().destroy();
}

function fmt(value, digits = 3, fallback = "N/A") {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return fallback;
  const n = Number(value);
  if (Math.abs(n) >= 1000) return n.toLocaleString(undefined, { maximumFractionDigits: 1 });
  return n.toLocaleString(undefined, { maximumFractionDigits: digits });
}

function showStatus(message, isError = false) {
  statusBox.textContent = message;
  statusBox.classList.remove("hidden", "error");
  if (isError) statusBox.classList.add("error");
}

function hideStatus() {
  statusBox.classList.add("hidden");
  statusBox.textContent = "";
}

function updateFileList(files) {
  selectedFiles = Array.from(files || []);
  fileList.innerHTML = "";
  selectedFiles.forEach(file => {
    const chip = document.createElement("span");
    chip.className = "file-chip";
    chip.textContent = `${file.name} · ${(file.size / 1024 / 1024).toFixed(2)}MB`;
    fileList.appendChild(chip);
  });
  uploadBtn.disabled = selectedFiles.length === 0;
}

pickBtn.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", e => updateFileList(e.target.files));

["dragenter", "dragover"].forEach(eventName => {
  dropZone.addEventListener(eventName, e => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  });
});

["dragleave", "drop"].forEach(eventName => {
  dropZone.addEventListener(eventName, e => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
  });
});

dropZone.addEventListener("drop", e => {
  updateFileList(e.dataTransfer.files);
});

clearBtn.addEventListener("click", () => {
  currentModels = [];     // 清空已经累计的模型结果
  destroyCharts();
  dashboard.classList.add("hidden");
  summaryCards.innerHTML = "";
  modelPanels.innerHTML = "";
  comparePanel.classList.add("hidden");
  hideStatus();
  fileInput.value = "";
  selectedFiles = [];
  updateFileList(null);
});

uploadBtn.addEventListener("click", async () => {
  if (!selectedFiles.length) return;

  const formData = new FormData();
  selectedFiles.forEach(file => formData.append("files", file));

  uploadBtn.disabled = true;
  showStatus("正在深度解析日志并构建图形化看板……");

  try {
    const res = await fetch("/api/upload", {
      method: "POST",
      body: formData
    });

    const data = await res.json();

    if (!res.ok) {
      throw new Error(data.detail || data.errors?.[0]?.error || "解析失败");
    }

    const newModels = data.models || [];
    const errors = data.errors || [];

    if (!newModels.length) {
      const keepMsg = currentModels.length ? "，已保留页面中已有的可视化结果" : "";
      showStatus(`本次没有解析到新的模型数据${keepMsg}。`, true);
      return;
    }

    const mergeInfo = mergeModels(newModels);
    renderDashboard(currentModels, errors, mergeInfo);
  } catch (err) {
    showStatus(`日志解析失败：${err.message}`, true);
  } finally {
    uploadBtn.disabled = selectedFiles.length === 0;
  }
});

function getModelKey(modelData) {
  const summary = modelData?.summary || {};
  return String(summary.sourceFile || summary.model || Math.random()).trim();
}

function mergeModels(newModels) {
  const merged = new Map();

  currentModels.forEach(model => {
    merged.set(getModelKey(model), model);
  });

  let added = 0;
  let replaced = 0;

  newModels.forEach(model => {
    const key = getModelKey(model);

    if (merged.has(key)) {
      replaced += 1;
    } else {
      added += 1;
    }

    merged.set(key, model);
  });

  currentModels = Array.from(merged.values());

  return {
    added,
    replaced,
    total: currentModels.length
  };
}

function renderDashboard(models, errors, mergeInfo = null) {
  destroyCharts();
  summaryCards.innerHTML = "";
  modelPanels.innerHTML = "";

  if (!models.length) {
    showStatus("未能识别到有效的可视化数据，请确认日志文件包含完整的 Ultralytics/YOLO 输出结构。", true);
    return;
  }

  dashboard.classList.remove("hidden");

  const msgPrefix = mergeInfo
    ? `分析就绪：本次新增 ${mergeInfo.added} 个，更新 ${mergeInfo.replaced} 个；当前共 ${mergeInfo.total} 个模型。`
    : `分析就绪：当前共 ${models.length} 个模型。`;

  const msg = errors.length
    ? `${msgPrefix} 跳过 ${errors.length} 个异常文件。`
    : msgPrefix;

  showStatus(msg, errors.length > 0);

  renderSummaryCards(models);
  renderCompareCharts(models);
  models.forEach(renderModelPanel);
}

function renderSummaryCards(models) {
  const bestMapModel = [...models]
    .sort((a, b) => (b.summary.mAP50_95 ?? -1) - (a.summary.mAP50_95 ?? -1))[0];

  const fastestModel = [...models]
    .filter(m => m.summary.totalMs !== null && m.summary.totalMs !== undefined)
    .sort((a, b) => a.summary.totalMs - b.summary.totalMs)[0];

  const lightestModel = [...models]
    .filter(m => m.summary.paramsM !== null && m.summary.paramsM !== undefined)
    .sort((a, b) => a.summary.paramsM - b.summary.paramsM)[0];

  const cards = [
    {
      label: "分析模型总数",
      value: models.length,
      hint: "已成功结构化"
    },
    {
      label: "最优 mAP50-95",
      value: fmt(bestMapModel?.summary.mAP50_95),
      hint: bestMapModel?.summary.model || "N/A"
    },
    {
      label: "峰值推理时延",
      value: fastestModel ? `${fmt(fastestModel.summary.totalMs, 2)} ms` : "N/A",
      hint: fastestModel?.summary.model || "日志缺省"
    },
    {
      label: "极简模型体积",
      value: lightestModel ? `${fmt(lightestModel.summary.paramsM, 2)} M` : "N/A",
      hint: lightestModel?.summary.model || "日志缺省"
    }
  ];

  cards.forEach(item => {
    const card = document.createElement("article");
    card.className = "metric-card";
    card.innerHTML = `
      <small>${item.label}</small>
      <strong>${item.value}</strong>
      <span>${item.hint}</span>
    `;
    summaryCards.appendChild(card);
  });
}

function renderCompareCharts(models) {
  if (models.length < 2) {
    comparePanel.classList.add("hidden");
    return;
  }

  comparePanel.classList.remove("hidden");

  const labels = models.map(m => m.summary.model || m.summary.sourceFile);

  charts.push(new Chart(document.getElementById("compareAccuracyChart"), {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "mAP50",
          data: models.map(m => m.summary.mAP50),
          backgroundColor: palette.cyan,
          borderRadius: 4
        },
        {
          label: "mAP50-95",
          data: models.map(m => m.summary.mAP50_95),
          backgroundColor: palette.primaryLight,
          borderRadius: 4
        }
      ]
    },
    options: baseOptions("精度对比矩阵", "模型", "指标分值")
  }));

  charts.push(new Chart(document.getElementById("compareEfficiencyChart"), {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "参数量 (M)",
          data: models.map(m => m.summary.paramsM),
          backgroundColor: palette.primary,
          borderRadius: 4
        },
        {
          label: "每张图像时延 (ms)",
          data: models.map(m => m.summary.totalMs),
          backgroundColor: palette.amber,
          borderRadius: 4
        },
        {
          label: "训练周期耗时 (h)",
          data: models.map(m => m.summary.trainHours),
          backgroundColor: palette.success,
          borderRadius: 4
        }
      ]
    },
    options: baseOptions("计算资源与效率差异", "模型", "数值")
  }));
}

function renderModelPanel(modelData) {
  const { summary, epochMetrics, classMetrics, warnings } = modelData;

  const node = template.content.cloneNode(true);

  node.querySelector(".model-source").textContent = summary.sourceFile;
  node.querySelector(".model-title").textContent = summary.model || summary.sourceFile;
  node.querySelector(".score-pill").textContent = `mAP50-95: ${fmt(summary.mAP50_95)}`;

  const warningBox = node.querySelector(".warnings");
  (warnings || []).forEach(w => {
    const pill = document.createElement("span");
    pill.className = "warning-pill";
    pill.textContent = w;
    warningBox.appendChild(pill);
  });

  const metricCanvas = node.querySelector(".metric-chart");
  const lossCanvas = node.querySelector(".loss-chart");
  const classCanvas = node.querySelector(".class-chart");
  const speedCanvas = node.querySelector(".speed-chart");

  modelPanels.appendChild(node);

  const epochs = (epochMetrics || []).map(r => r.epoch);
  const hasEpochMetrics = epochMetrics && epochMetrics.length > 0;

  charts.push(new Chart(metricCanvas, {
    type: "line",
    data: {
      labels: epochs,
      datasets: [
        {
          label: "Precision",
          data: (epochMetrics || []).map(r => r.precision),
          borderColor: palette.primaryLight,
          tension: 0.2,
          pointRadius: 1
        },
        {
          label: "Recall",
          data: (epochMetrics || []).map(r => r.recall), // 修正：原代码为 r.cyan 导致 Recall 曲线空白
          borderColor: palette.cyan,
          tension: 0.2,
          pointRadius: 1
        },
        {
          label: "mAP50",
          data: (epochMetrics || []).map(r => r.mAP50),
          borderColor: palette.success,
          tension: 0.2,
          pointRadius: 1.5
        },
        {
          label: "mAP50-95",
          data: (epochMetrics || []).map(r => r.mAP50_95),
          borderColor: palette.rose,
          tension: 0.2,
          pointRadius: 1.5
        }
      ]
    },
    options: baseOptions(
      hasEpochMetrics ? "验证收敛指标趋势 (Validation Metrics)" : "验证曲线：未捕获到逐轮数据",
      "Epoch",
      "指标分值"
    )
  }));

  charts.push(new Chart(lossCanvas, {
    type: "line",
    data: {
      labels: epochs,
      datasets: [
        {
          label: "box_loss",
          data: (epochMetrics || []).map(r => r.trainBoxLoss),
          borderColor: palette.cyan,
          tension: 0.2,
          pointRadius: 0
        },
        {
          label: "cls_loss",
          data: (epochMetrics || []).map(r => r.trainClsLoss),
          borderColor: palette.amber,
          tension: 0.2,
          pointRadius: 0
        },
        {
          label: "dfl_loss",
          data: (epochMetrics || []).map(r => r.trainDflLoss),
          borderColor: palette.rose,
          tension: 0.2,
          pointRadius: 0
        }
      ]
    },
    options: baseOptions("损失函数迭代收敛状态", "Epoch", "Loss Value")
  }));

  const classRows = (classMetrics || []).filter(r => r.class !== "all");

  charts.push(new Chart(classCanvas, {
    type: "bar",
    data: {
      labels: classRows.map(r => r.class),
      datasets: [
        {
          label: "mAP50",
          data: classRows.map(r => r.mAP50),
          backgroundColor: palette.primaryLight,
          borderRadius: 3
        },
        {
          label: "mAP50-95",
          data: classRows.map(r => r.mAP50_95),
          backgroundColor: palette.cyan,
          borderRadius: 3
        }
      ]
    },
    options: baseOptions(
      classRows.length ? "细分类别指标差异评估" : "类别指标：日志未包含分类子项",
      "类别",
      "指标值"
    )
  }));

  charts.push(new Chart(speedCanvas, {
    type: "bar",
    data: {
      labels: ["参数量(M)", "GFLOPs", "训练时长(h)", "算子推理(ms)", "流水线总耗时(ms)"],
      datasets: [{
        label: "复杂度 / 速度度量",
        data: [
          summary.paramsM,
          summary.gflops,
          summary.trainHours,
          summary.inferenceMs,
          summary.totalMs
        ],
        backgroundColor: [
          palette.primary,
          palette.cyan,
          palette.success,
          palette.amber,
          palette.rose
        ],
        borderRadius: 4
      }]
    },
    options: {
      ...baseOptions("多维性能拓扑指标", "核心硬指标", "度量数值"),
      plugins: {
        legend: {
          display: false
        },
        title: {
          display: true,
          text: "多维性能拓扑指标",
          color: "#0f172a", // 明确指定为深 slate 蓝
          font: {
            size: 13,
            weight: "600"
          }
        }
      }
    }
  }));
}

function baseOptions(title, xTitle, yTitle) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      title: {
        display: true,
        text: title,
        color: "#0f172a", // 明确指定为深 slate 蓝
        font: {
          size: 13,
          weight: "600"
        }
      },
      legend: {
        labels: {
          usePointStyle: true,
          boxWidth: 6,
          font: {
            size: 10
          }
        },
        position: "top"
      },
      tooltip: {
        intersect: false,
        mode: "index",
        padding: 10,
        cornerRadius: 8
      }
    },
    interaction: {
      intersect: false,
      mode: "nearest"
    },
    layout: {
      padding: {
        bottom: 12 // 显式留出底部间距，防止长标签被视窗截断
      }
    },
    scales: {
      x: {
        ticks: { color: "#475569" }, // 显式加深 X 轴刻度字色
        title: {
          display: true,
          text: xTitle,
          color: "#64748b",
          font: {
            size: 10
          }
        },
        grid: {
          display: false
        }
      },
      y: {
        ticks: { color: "#475569" }, // 显式加深 Y 轴刻度字色
        title: {
          display: true,
          text: yTitle,
          color: "#64748b",
          font: {
            size: 10
          }
        },
        grid: {
          borderDash: [4, 4],
          color: "#e2e8f0" // 柔和的浅灰色网格虚线
        },
        beginAtZero: false
      }
    }
  };
}