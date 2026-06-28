const { spawn } = require('child_process');

let pyProcess = null;
let stdoutBuffer = '';

// 🆕 请求队列，替代单一的 currentResolve/currentReject
const requestQueue = [];

/**
 * 🚩 1. 初始化常驻 Python 状态机
 */
function initPersistentPythonBackend() {
    if (pyProcess !== null) return;

    console.log("🚀 [Bridge] 正在初始化常驻 Python 算法引擎单例...");

    const inlinePythonCode = `
import sys, json
from PIL import Image
from pipeline.pipeline import pipeline_center

sys.stdout.write("PYTHON_READY\\n")
sys.stdout.flush()

while True:
    try:
        line = sys.stdin.readline()
        if not line:
            break
        payload = json.loads(line.strip())
        
        action = payload.get("action", "execute")
        step_id = payload["stepId"]
        args = payload.get("args", {})
        render_params = payload.get("renderParams", {})
        
        step_res = {}
        
        if action == "execute":
            if step_id == 1:
                step_res = pipeline_center.execute_step_1(input_path=args["input_path"], source_type=args.get("source_type", "file"))
            elif step_id == 2:
                step_res = pipeline_center.execute_step_2(ransac_threshold=float(args["ransac_threshold"]))
            elif step_id == 3:
                step_res = pipeline_center.execute_step_3(dbscan_eps=float(args["dbscan_eps"]), dbscan_min_points=int(args["dbscan_min_points"]))
            elif step_id == 4:
                step_res = pipeline_center.execute_step_4(config=args["config"])
            elif step_id == 5:
                step_res = pipeline_center.execute_step_5(cfg_file=args["cfg_file"], ckpt_path=args["ckpt_path"], images_database=args["images_database"], device=args.get("device", "cuda"))
        else:
            step_res = pipeline_center.get_cached_step_data(step_id)
        
        points_list = pipeline_center.get_render_points(
            step_id=step_id, 
            sub_channel=render_params.get("sub_channel", 0), 
            pc_idx=render_params.get("pc_idx", 0)
        )
        
        output = {"status": "success", "step_data": step_res, "render_points": points_list}
        sys.stdout.write("===DATA_START===\\n" + json.dumps(output) + "\\n===DATA_END===\\n")
        sys.stdout.flush()
        
    except Exception as e:
        output = {"status": "error", "error": str(e)}
        sys.stdout.write("===DATA_START===\\n" + json.dumps(output) + "\\n===DATA_END===\\n")
        sys.stdout.flush()
`;

    pyProcess = spawn('python3', ['-u', '-c', inlinePythonCode]);

    pyProcess.stdout.on('data', (data) => {
        const chunk = data.toString();
        
        if (chunk.includes("PYTHON_READY")) {
            console.log("🟢 [Bridge] 后端 Python 常驻环境完全就绪。");
            return;
        }

        stdoutBuffer += chunk;

        if (stdoutBuffer.includes("===DATA_END===\n")) {
            const startIndex = stdoutBuffer.indexOf("===DATA_START===\n");
            const endIndex = stdoutBuffer.indexOf("===DATA_END===\n");

            if (startIndex !== -1 && endIndex !== -1 && endIndex > startIndex) {
                const jsonRaw = stdoutBuffer.substring(startIndex + 17, endIndex).trim();
                
                // 🆕 从队列头部取一个等待者
                const pending = requestQueue.shift();
                
                if (pending) {
                    try {
                        const res = JSON.parse(jsonRaw);
                        if (res.status === 'success') {
                            pending.resolve(res);
                        } else {
                            pending.reject(new Error(res.error));
                        }
                    } catch (e) {
                        pending.reject(new Error(`[Bridge] 核心 JSON 帧解析失败: ${e.message}`));
                    }
                }
                
                stdoutBuffer = '';
            }
        }
    });

    pyProcess.stderr.on('data', (data) => {
        let errStr = data.toString().trim();
        if (errStr.length > 500) {
            errStr = errStr.substring(0, 500) + `\n\n⚠️ [... 过滤掉了随后的 ${errStr.length - 500} 个字符的大体积点云数据矩阵输出，防止主进程崩溃 ...]`;
        }
        console.error(`🔴 [Python Log]: ${errStr}`);
    });

    pyProcess.on('close', (code) => {
        console.log(`⚠️ [Bridge] Python 后端守护进程已断开，状态码: ${code}`);
        // 🆕 拒绝所有未完成的请求
        while (requestQueue.length > 0) {
            const pending = requestQueue.shift();
            pending.reject(new Error(`Python 进程意外退出，状态码: ${code}`));
        }
        pyProcess = null;
    });
}

/**
 * 🚀 执行分步核心动作（🆕 请求队列模式，支持并发调用）
 */
function executePipelineStep(stepId, args, renderParams, action = "execute") {
    return new Promise((resolve, reject) => {
        if (!pyProcess) {
            reject(new Error("Python 后端未启动，请先执行初始化"));
            return;
        }

        // 🆕 推入队列
        requestQueue.push({ resolve, reject });

        // 清空缓冲区（确保上一次残留不影响本次）
        stdoutBuffer = '';

        pyProcess.stdin.write(JSON.stringify({ action, stepId, args, renderParams }) + '\n');
    });
}

module.exports = {
    initPersistentPythonBackend,
    executePipelineStep
};
