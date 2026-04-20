项目总览（给合作者的工作说明书，纯文本版）

0. 重要约定
- 本仓库不再维护/生成 Markdown 文档（*.md 已被清理）。本文件为 README.txt。
- 评估默认依赖 3 个服务：Controller / Detector / Prompt Manager（它们是独立 Flask 服务）。


1. 这个项目的目标与核心创新点（一句话）
把“在仿真里执行任务的成功/失败”变成可积累、可复用的显式知识（Skill Graph + Learning Contract），并在失败时用 LLM 逆向工程出可验证的 Meta‑Instruction（子技能），再回到仿真里验证，形成闭环迭代。


2. 仓库目录结构与文件作用（按你最常用的路径来讲）

2.1 顶层服务（3 个 Flask 服务）
- controller/app.py
  - ManiAgent Controller 服务（默认端口 9500）
  - 负责：接收图像/任务描述等输入，调用 LLM/策略生成动作序列（或动作队列），供仿真执行端使用
  - 关键：Task Evolution 的评估会通过 base_url=http://localhost:9500 调用它

- detector/app.py
  - 视觉检测/识别服务（默认端口 4399）
  - 负责：图像解析、检测/标注、必要时调用 VLM/LLM 辅助（项目里用于失败分析/诊断数据来源之一）

- prompt_manager/app.py
  - Prompt 模板管理服务（默认端口 4599）
  - 负责：为 Controller 等模块构造系统提示词/任务模板/示例（我们后续在 meta instruction 生成里已经部分绕开它以避免 prompt 过长）

2.2 Task Evolution 研究实现（我们的核心新增）
目录：task_evolution/

入口脚本：
- task_evolution/run_simpler_evaluation_with_task_evolution.py
  - 兼容 ManiAgent benchmark 的启动方式（--config + --set）
  - 内部调用 TaskEvolutionSimplerEvaluator 执行“Task Evolution 版”的 SimplerEnv 评估

- task_evolution/run_task_evolution_evaluation.py
  - 另一个评估入口（用于非 Simpler 或更通用的评估流程）

核心编排：
- task_evolution/src/task_evolution_loop.py（TaskEvolutionLoop）
  - 这是“创新流程闭环”的核心 orchestrator：
    1) 执行任务
    2) 失败检测
    3) 失败诊断（FailureDiagnoser）
    4) 生成 Meta‑Instruction（MetaInstructionGenerator）
    5) 在仿真里验证候选 Meta‑Instruction（成功则沉淀 skill；失败则递归）
    6) 更新 Skill Graph

失败相关：
- task_evolution/src/failure_analyzer/failure_detector.py
  - 负责：把一次执行结果判定为 success/failure（例如 done/truncated/info.success 等）

- task_evolution/src/failure_analyzer/failure_collector.py
  - 负责：把失败 episode 的关键信息收集成 failure_data（帧/视频路径/日志/可用的观测等）

- task_evolution/src/failure_analyzer/failure_diagnoser.py（FailureDiagnoser）
  - 负责：调用 VLM/LLM 对 failure_data 做根因诊断，输出结构化 diagnosis：
    root_cause / symptoms / suggested_fix / confidence
  - 注意：我们做过代理变量兼容处理（避免 httpx/openai 初始化因代理环境变量报错）

Meta‑Instruction 相关：
- task_evolution/src/meta_instruction/meta_instruction_generator.py（MetaInstructionGenerator）
  - 负责：基于“原任务 + failure_diagnosis”逆向工程生成若干条 Meta‑Instruction 候选
  - 注意：我们做过 JSON 解析稳健性增强、max_tokens 增加、并绕开 Prompt Manager 以避免 prompt 过长/截断

Skill Graph / Learning Contract（知识沉淀层）
- task_evolution/src/success_handler/learning_contract.py（LearningContract）
  - 负责：把一次“成功”结构化成契约（成功条件、上下文、可复现信息等）

- task_evolution/src/success_handler/success_collector.py（SuccessCollector）
  - 负责：保存 success_data（并做 numpy 类型到 JSON 可序列化类型的转换）

- task_evolution/src/skill_graph/skill_graph.py（SkillGraph）
  - 负责：节点/边的存储、加载、统计、持久化（data/skill_graph/skill_graph.json）

- task_evolution/src/skill_graph/skill_node.py（SkillNode）
  - 负责：skill 节点结构（skill_id、描述、契约、来源、状态等）

仿真执行与可视化/视频
- task_evolution/src/evaluation/task_evolution_simpler_evaluator.py（TaskEvolutionSimplerEvaluator）
  - 继承 ManiAgent 的 SimplerEvaluator
  - 用 TaskEvolutionLoop 替换原本的“直接评估”，从而把失败→生成→验证闭环插入评估流程
  - 重要：目前它会基于 env_name 映射出一个默认 task_description（见 env_name_to_task），
    这会覆盖你在命令行 --set task-description 传入的文本（这是当前已知限制/待改进点）

- task_evolution/src/evaluation/task_evolution_evaluator.py（SimplerEnvExecutor）
  - 真正与 ManiSkill2 环境交互：reset/step、把 policy 输出动作拼成 7 维 action_array
  - 实时可视化：env.unwrapped.render_human()
  - 视频保存：将每步 RGB 帧写为 mp4（result_simpler_gpt-5/task_evolution_videos/*.mp4）
  - 数据质量检查：对 image/depth/camera_params/action/action_array/env response 做非空/类型/形状/范围校验

Controller 集成
- task_evolution/src/integration/controller_client.py（ControllerClient）
  - 负责：HTTP 调用 Controller（/process_frame 等），屏蔽 multipart/form-data、返回解析等细节

配置与数据
- task_evolution/src/utils/config.py
  - 负责：加载 task_evolution/configs/default_config.yaml 等，并提供 openai/base_url 等配置访问

- task_evolution/configs/
  - default_config.yaml：Task Evolution 的默认配置（研究流程参数、开关等）
  - failure_test_config.json：较简单的“容易失败”参数集合（用于收集失败样本/触发闭环）
  - failure_test_combined_config.json：组合难度的“容易失败”参数集合（更容易触发失败与多样失败）

- task_evolution/data/
  - skill_graph/skill_graph.json：Skill Graph 持久化文件
  - successes/：成功样本的落盘（success_data.json）
  - failures/：失败样本的落盘（如果启用）


3. 整体框架的具体流程（从“开始跑仿真”到“成功/失败后继续”）

3.1 单次 episode 的执行链路（真实在跑的那条）
1) 评估入口 run_simpler_evaluation_with_task_evolution.py 读取 benchmark 配置（YAML）+ 命令行覆盖
2) 创建 TaskEvolutionSimplerEvaluator（继承 SimplerEvaluator）
3) 创建 policy model（当前常用 vla，它内部会去调 Controller）
4) 对每个 episode：
   - TaskEvolutionLoop.execute_task(task_description, scene_info, execution_callback=SimplerEnvExecutor.execute_task)
5) SimplerEnvExecutor.execute_task 里：
   - build_maniskill2_env(...) 创建 ManiSkill2 环境
   - env.reset() 获取 obs
   - 每步：
     a. model.step(image, depth, camera_params, obs, task_description) 得到 raw_action/action dict
     b. 拼成 action_array=[world_vector(3)+rot_axangle(3)+gripper(1)] 并 env.step(action_array)
     c. 收集帧、可视化 render_human、数据质量检查
   - episode 结束：保存 mp4（success_*/failure_*）

3.2 成功分支（沉淀知识）
- FailureDetector 判定为成功后：
  - SuccessCollector 落盘 success_data.json（含视频路径/最终信息等）
  - LearningContract 创建并写入 Skill Graph（节点数会 +1）
  - 注意：当前边（依赖关系）还未形成丰富结构，更多是“节点沉淀”为主（见第 7 节进度）

3.3 失败分支（创新点的闭环）
- FailureDetector 判定失败后：
  1) FailureCollector 收集 failure_data
  2) FailureDiagnoser 调用 VLM/LLM 产出结构化 failure_diagnosis
  3) MetaInstructionGenerator 生成 N 条 Meta‑Instruction 候选（每条含 reasoning/expected_outcome/confidence）
  4) TaskEvolutionLoop 逐个尝试候选：
     - 把候选 meta_instruction 当成新的 task_description，再回到仿真里跑一轮验证
     - 成功：把这个 meta_instruction 作为“有效 skill”沉淀到 Skill Graph
     - 失败：递归（meta‑instruction 也当成新任务去诊断/再生成/再验证），直到达到 max_recursion_depth


4. 一个现实可执行任务的实例（我们推荐的演示任务）

推荐实例：PutSpoonOnTableClothInScene-v0（“把勺子放到毛巾/桌布上”）
- 这是 Simpler/ManiSkill2_real2sim 明确注册的环境，成功判定也针对“spoon on towel/table cloth”。

示例运行的关键点：
- 一定要把 env-name 指到 PutSpoonOnTableClothInScene-v0
- scene-name 推荐 bridge_table_1_v1（项目里经常使用的场景）
- 注意：当前 TaskEvolutionSimplerEvaluator 会根据 env_name 自动映射 task_description，
  所以你写 “task-description=...” 可能不会生效（这是现状；见第 7 节的“未完全验证/待修”）


5. 可用的仿真任务列表（已从代码注册表枚举）
以下 env_name 来自 ManiSkill2_real2sim 的 @register_env(...)：

5.1 Bridge / WidowX 相关（你最常用）
- GraspSingleBridgeSpoonInScene-v0
- PutSpoonOnTableClothInScene-v0
- PutCarrotOnPlateInScene-v0
- StackGreenCubeOnYellowCubeInScene-v0
- StackGreenCubeOnYellowCubeBakedTexInScene-v0
- PutEggplantInBasketScene-v0

5.2 Google / Drawer / MoveNear
- MoveNearGoogleInScene-v0
- MoveNearGoogleBakedTexInScene-v0
- MoveNearGoogleBakedTexInScene-v1
- MoveNearAltGoogleCameraInScene-v0
- MoveNearAltGoogleCamera2InScene-v0
- OpenDrawerCustomInScene-v0 / OpenTopDrawerCustomInScene-v0 / OpenMiddleDrawerCustomInScene-v0 / OpenBottomDrawerCustomInScene-v0
- CloseDrawerCustomInScene-v0 / CloseTopDrawerCustomInScene-v0 / CloseMiddleDrawerCustomInScene-v0 / CloseBottomDrawerCustomInScene-v0
- PlaceIntoClosedDrawerCustomInScene-v0 / PlaceIntoClosedTopDrawerCustomInScene-v0 / PlaceIntoClosedMiddleDrawerCustomInScene-v0 / PlaceIntoClosedBottomDrawerCustomInScene-v0

5.3 多种 GraspSingle 物体（罐子/水果/海绵等）
- GraspSingleOpenedCokeCanInScene-v0（以及多种 opened/distractor/alt camera 变体）
- GraspSingleCokeCanInScene-v0
- GraspSinglePepsiCanInScene-v0 / GraspSingleOpenedPepsiCanInScene-v0
- GraspSingleSpriteCanInScene-v0 / GraspSingleOpenedSpriteCanInScene-v0
- GraspSingle7upCanInScene-v0 / GraspSingleOpened7upCanInScene-v0
- GraspSingleFantaCanInScene-v0 / GraspSingleOpenedFantaCanInScene-v0
- GraspSingleRedBullCanInScene-v0 / GraspSingleOpenedRedBullCanInScene-v0
- GraspSingleAppleInScene-v0 / GraspSingleOrangeInScene-v0
- GraspSingleBluePlasticBottleInScene-v0
- GraspSingleSpongeInScene-v0
- GraspSingleRandomObjectInScene-v0
- GraspSingleDummy-v0


6. “启动任务”的命令（不包含启动 3 个服务器；你需要自己先确保服务已启动）

6.1 常规版（easy / baseline，倾向成功）
示例：抓勺子（桥桌场景）
cd /home/linux/mani-agent/task_evolution
unset ALL_PROXY all_proxy HTTP_PROXY http_proxy HTTPS_PROXY https_proxy
DISPLAY=${DISPLAY:-:0}
/home/linux/anaconda3/envs/simpler_env/bin/python3 run_simpler_evaluation_with_task_evolution.py \
  --config ../benchmark/evaluation/configs/simpler/example_simpler.yaml \
  --set env-name GraspSingleBridgeSpoonInScene-v0 \
  --set scene-name bridge_table_1_v1 \
  --set rgb-overlay-path "" \
  --verbose

示例：把勺子放到毛巾（推荐的“spoon -> towel”任务）
cd /home/linux/mani-agent/task_evolution
unset ALL_PROXY all_proxy HTTP_PROXY http_proxy HTTPS_PROXY https_proxy
DISPLAY=${DISPLAY:-:0}
/home/linux/anaconda3/envs/simpler_env/bin/python3 run_simpler_evaluation_with_task_evolution.py \
  --config ../benchmark/evaluation/configs/simpler/example_simpler.yaml \
  --set env-name PutSpoonOnTableClothInScene-v0 \
  --set scene-name bridge_table_1_v1 \
  --set rgb-overlay-path "" \
  --verbose

输出位置：
- 评估结果：task_evolution/result_simpler_gpt-5/task_evolution_evaluation_YYYYMMDD_HHMMSS/
- 视频（Task Evolution 自己额外存一份）：task_evolution/result_simpler_gpt-5/task_evolution_videos/*.mp4
- Skill Graph：task_evolution/data/skill_graph/skill_graph.json

6.2 难完成版（hard，用于“更容易失败→触发闭环”）
原则：收紧 max_episode_steps + 改变 robot/object 初始范围（参考 failure_test_combined_config.json）

示例：抓勺子（更容易失败版本）
cd /home/linux/mani-agent/task_evolution
unset ALL_PROXY all_proxy HTTP_PROXY http_proxy HTTPS_PROXY https_proxy
DISPLAY=${DISPLAY:-:0}
/home/linux/anaconda3/envs/simpler_env/bin/python3 run_simpler_evaluation_with_task_evolution.py \
  --config ../benchmark/evaluation/configs/simpler/example_simpler.yaml \
  --set env-name GraspSingleBridgeSpoonInScene-v0 \
  --set scene-name bridge_table_1_v1 \
  --set rgb-overlay-path "" \
  --set max-episode-steps 30 \
  --set obj-episode-range "[0,1]" \
  --set robot-init-x-range "[0.35,0.35,1]" \
  --set robot-init-y-range "[0.20,0.20,1]" \
  --set obj-init-x-range "[0.45,0.45,1]" \
  --set obj-init-y-range "[0.35,0.35,1]" \
  --verbose


7. 目前进度 / 已验证可行的点 / 未完全验证的点（重要）

7.1 已验证可行（我们已经实跑过并产出结果）
- Controller 集成链路可用：
  - benchmark 的 vla policy 能通过 base_url 调 Controller（HTTP 200），并能驱动 ManiSkill2 env.step。

- 仿真交互是真实的：
  - 我们已在 ManiSkill2 环境中完成了多次 episode，产生真实 mp4 录像，且 success/failure 与日志一致。

- 视频保存与数据质量检查已跑通：
  - SimplerEnvExecutor 每步收集 RGB 帧，最终 write_video 输出 mp4；
  - 对 image/depth/camera_params/action/step 返回值做了非空/类型/维度等检查。

- 失败→诊断→生成 Meta‑Instruction 的主链路可触发：
  - FailureDiagnoser 可以返回结构化诊断；
  - MetaInstructionGenerator 可以生成多候选（并做 JSON 解析稳健性处理）。

- Skill Graph 的“持久化写入/加载”已跑通：
  - 成功时会创建 Learning Contract，并把 skill 节点写入 data/skill_graph/skill_graph.json；
  - 下次启动会加载已有节点数（日志里能看到“技能图已加载: X个节点”）。

7.2 还没有“完全验证”的点（我们需要诚实写给合作者）
- Skill Graph 的“真实性/有用性”尚未完全验证：
  - 当前验证的是：节点能写入、能加载、能记录成功样本；
  - 但“在遇到相似失败时能稳定复用并提高成功率”的统计性验证还不足（需要更系统的对照实验与更多 episode）。

- 元提示（Meta‑prompt）工程的“有效性”尚未严格定量：
  - 我们能生成候选，但候选是否真的针对根因、是否在仿真里提升成功率，需要更严格的 ablation（例如：不使用诊断/不使用模板/不同 prompt 版本对比）。

- 失败诊断质量受数据限制：
  - 目前 failure_diagnosis 主要依赖视觉/日志；缺乏本体感觉/力反馈/接触事件等，会导致诊断较泛化。

- 一个已知实现限制（影响你用自然语言指定任务）：
  - task_evolution/src/evaluation/task_evolution_simpler_evaluator.py 目前会按 env_name 映射 task_description（env_name_to_task），
    这会导致你在命令行传入 --set task-description 可能不生效。
  - 后续要做：让 evaluator 优先使用 config.task_description（你传进来的文本），没有再 fallback 到映射。


8. 其他注意事项（跑实验前先看）
- 实时可视化窗口能否弹出，取决于运行机器是否有可用的 GUI/X11（DISPLAY 设置只是必要条件之一，不是充分条件）。
- 代理环境变量可能影响 openai/httpx 初始化；我们在 FailureDiagnoser/MetaInstructionGenerator 做过临时 unset 处理，但仍建议运行评估时先 unset 代理变量。
- 输出会比较“分散”：benchmark 自己有 result_simpler_gpt-5/，task_evolution 也有 result_simpler_gpt-5/；合作者需以本 README 的“输出位置”小节为准。


