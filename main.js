const { app, BrowserWindow, ipcMain } = require('electron')
const path = require('path')
const pipelineBridge = require('./pipeline_bridge')

function createWindow () {
  const win = new BrowserWindow({
    width: 1300,
    height: 850,
    title: "点云数字化装配系统平台",
    backgroundColor: '#1a1a1a',
    webPreferences: {
      nodeIntegration: true,
      contextIsolation: false,
      nodeIntegrationInSubFrames: true
    },
    webSecurity: false, 
    allowRunningInsecureContent: true
  })

  win.loadFile('index.html')
}

ipcMain.handle('connect-backend-engine', async (event) => {
  try {
    pipelineBridge.initPersistentPythonBackend();
    return { status: "success", message: "Python state-machine backend invoked." };
  } catch (err) {
    return { status: "error", error: err.message };
  }
});

// 🆕 修复：透传 payload.action
ipcMain.handle('execute-pipeline-step', async (event, payload) => {
  const { stepId, args, renderParams, action } = payload;
  return await pipelineBridge.executePipelineStep(stepId, args, renderParams, action || "execute");
});

ipcMain.handle('request-step-points', async (event, payload) => {
  const { stepId, renderParams } = payload;
  try {
    return await pipelineBridge.executePipelineStep(stepId, {}, renderParams, "preview");
  } catch (err) {
    console.error(`🔴 [Main Process] 跨端调度错误:`, err);
    return { status: "error", error: err.message, render_points: [] };
  }
});

app.whenReady().then(() => {
  createWindow()
  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow()
  })
})

app.on('window-all-closed', () => {
  console.log("🛑 [Main Process] 所有窗口已关闭");
  if (process.platform !== 'darwin') {
    app.quit();
  }
})