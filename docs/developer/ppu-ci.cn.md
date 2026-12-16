# SAIL PPU CI

[English](ppu-ci.en.md) | 中文

复用 NVIDIA recipe、UT/FT 驱动和数值比较器。SAIL 只维护准入与选例、平台环境、
runner/NAS 接线、M890 golden 和结果汇总；不在适配层重新实现模型测试。

## 流程与触发

```mermaid
flowchart TD
    S[已有同步流程：发布成功] --> A[cicd-ppu：准入与固定 SHA]
    P[main/dev push、merge queue] --> A
    I[有写权限的用户在 PR 评论 /ci 和当前 head SHA] --> A
    A --> Q{文档或纯 CI 编排 PR？}
    Q -->|是| X[豁免设备测试]
    Q -->|否| C[ppu-execute：读取 recipe，生成计划]
    C --> D[CPU：资产预检查]
    D --> E[CPU：构建与校验 runtime bundle]
    E --> B[Bundle 落 NAS；单卡 PPU 环境验证]
    B --> U[SAIL Pod：UT]
    U -->|通过| F[SAIL Pod：上游 FT 驱动与比较器]
    F --> R[汇总结果并更新状态]
```

- 同步沿用现有 main 候选 PR / dev 直接发布机制。发布后通过 `sync_request`
  调用 `cicd-ppu.yml`，无需依赖 `GITHUB_TOKEN` push 再触发 Actions。
- 普通 push、同步和已获授权的无标签 PR：UT quick、FT L0、运行一次、每 case 30 分钟训练预算。
  `Run tests` 选择轻量观察，`Run functional tests` 扩大数值测试到 L1。
- 文档和纯编排 PR 豁免设备；镜像、依赖、执行脚本、recipe、golden 和模型代码仍需测试。
  自动 combined 路径先 UT 后 FT，共用 runtime bundle；任一失败则组合失败。
- 手动 `cicd-ppu.yml` 支持单 UT bucket、FT assets 或 regression。assets 不训练；
  release tag 当前只执行 UT。手动诊断使用受信任的 main/dev 分支。
- `ppu-control-tests.yml` 是独立的 CPU 脚本回归，覆盖相关路径 PR（包括 `pyproject.toml` 和 `uv.lock`）及手动运行，
  不是每次 Build/UT/FT 的前置 job，也不消耗 PPU。

`ppu_policy.py` 集中维护规则；`ppu_pr_authorize.py` 读取 GitHub 状态、固定 head/base/merge SHA，
并在排队后复查，防止旧提交的结果用于新提交。

## PR 评论触发

先处理合并冲突和已有的 CPU 检查，再将本仓库 PR 转为 Ready。由维护者单独发一行顶层评论，将示例替换成当前 head 的完整 SHA。

```text
/ci 0123456789abcdef0123456789abcdef01234567
```

也支持 `/ci https://github.com/flytiger-eco/Megatron-LM-for-sail/commit/<40 位 SHA>`。
评论者须具有 write、maintain 或 admin 权限。新提交需要新指令。编辑评论、更新代码、
更改标签和转为待评审都不会自动启动 PR 的 PPU 测试。先设置范围标签再发指令。
草稿和外部 fork 不运行设备测试。分支诊断入口不再接收 PR 编号。

默认分支的 `cicd-ppu.yml` 处理新建的 `issue_comment`，复核评论、用户权限及当前 head。
main 使用自己的控制代码，dev 请求交给 `cicd-ppu.yml@dev` 再次校验。
只有确认合并提交的父提交依次为当前 base 和 head 后，才会测试合并结果并向 head 写状态。
上线顺序为先部署 dev 的可复用工作流，再部署 main 的评论入口和同步转交。
回滚时先恢复 main 的调用方，再撤回 dev 接收端。

## 重跑 PR

PPU Build、UT 和 FT 的 cluster-task 总额度为 7140 分钟（119 小时），
包含资源排队、启动和执行；外层自托管 job 为 7200 分钟（5 天），为准备和收尾留出 1 小时余量。
当前共享 action 仍将排队计入总耗时；本仓库通过增加额度缓解排队中断，不依赖新的超时接口。
Quick UT 六组各 60 分钟，总计 360 分钟；完整 UT 和 FT 保留各用例原有的执行预算。
CPU 镜像构建及缓存构建 job 放宽到 GitHub 托管 runner 的上限 360 分钟。
5 天是自托管 job 的平台上限。GitHub 任务令牌最长有效 24 小时，超过此期限可能导致
GitHub API 校验和结果上传失败；放宽超时不延长凭据有效期，也不保证跨多天任务能完整收尾。
仍可手动取消任务并清理资源。

基础设施临时失败时，可以直接使用 GitHub 的 **Re-run failed jobs**；成功的构建会被复用。
**Re-run all jobs** 会重新校验 PR，并按当前目标分支和测试标签生成计划。
重跑者需要仓库写权限；旧任务不能覆盖更新的任务，PR head 已变化时应运行当前 PR。
如果部分重跑发现 base 或测试范围已变化，使用 **Re-run all jobs** 重新生成计划。

旧工作流的重跑沿用原版本。切换入口后，请用当前 head 的新评论发起验证。

## 维护入口

下表脚本均在 `.github/scripts/`，完整路径除外；只为实际平台差异保留适配，不增加通用 CI 框架。

| 内容 | 入口 |
|---|---|
| 触发、权限、测试范围 | `ppu_policy.py`、`ppu_pr_authorize.py`；UT quick 清单 `.github/ppu-pr-tests.json` |
| UT | `ppu_ci.py`、`ppu_ci_run.sh`、`ppu_pytest_policy.py`，调用上游 UT 驱动 |
| FT 选例与运行 | `ppu_functional.py`、`ppu_functional_runtime.py`，调用上游 `run_ci_test.sh` |
| 平台环境 | `.github/docker/Dockerfile.ppu-ci`、`ppu_ci_container.py`、`ppu_functional_environment.py` |
| 数据与 tokenizer | `ppu_ci_paths.py`、`ppu_functional_hf.py`、`.github/ppu-functional-tokenizers.json` |
| 结果与日志 | `ppu_functional_results.py`、`ppu_functional_pytest.py`、`ppu_ci_export.py` |

仓库变量 `PPU_CI_ENABLED=true` 开启设备流程；GitHub environment 使用 `ppu-ci`。
存储接线使用 secrets：`PPU_HOST_VOLUMES`、`PPU_CPU_RUN_ROOT`、`PPU_POD_RUN_ROOT`、
`PPU_CPU_ASSETS_ROOT`、`PPU_POD_ASSETS_ROOT`。CPU 与 Pod 路径必须映射到同一共享数据。
公共 artifacts 只导出 JSON 报告/指标、原始模型配置、文本日志及必要的控制脚本，并脱敏路径。
其余文件（含展开配置、TensorBoard、checkpoint 和缓存）保留 NAS；不另建上传文件清单协议。

## 运行环境交付与缓存

GitHub CPU runner 使用 BuildKit 和 SAIL 基础镜像，构建并离线验证绑定 target/control SHA 的
runtime bundle。可访问 NAS 的 CPU runner 校验并一次性暂存 `environment.tar.gz`。
PPU Pod 使用解析为不可变 digest 的固定 SAIL SDK 镜像，再校验、解压共享 bundle。
准备阶段使用单张 M890P 验证环境；UT/FT worker 保留计划中的设备拓扑。
combined UT/FT 共用已暂存的 bundle。

Bundle 将源码和编译产物还原到 `/opt/ppu-ci-source`，将 Python 环境还原到
`/opt/ppu-ci-venv`，与 cluster-task 工作区 `/opt/megatron-lm` 分开。
依赖由 uv 读取被测提交的 `pyproject.toml` 和 `uv.lock`，叠加
`.github/docker/ppu-dependencies.toml` 中的 PPU 固定版本、ABI 约束和 CI 工具后锁定并安装。
生成临时项目时，只保留基础依赖、PPU 配置选择的 extras 和依赖组，以及它们引用的组。
未选中的推理、文档等组件不参与统一解算。已选依赖仍沿用各分支的社区声明，
与 SDK 约束冲突时构建会明确失败。不要用旧缓存冒充新环境的验证结果。
PyPI 包通过 Flytiger 下载代理获取，保留 uv 的锁文件哈希校验。
依赖缓存包含上游锁文件和适配配置，测试前由 uv 检查安装版本与适配锁文件是否一致。
依赖安装与源码编译在 CPU 构建阶段完成，设备 worker 内不现场安装。
准备阶段检查依赖和 UT tokenizer 缓存；各 UT bucket 验证共享运行环境、数据交付及设备可见性后运行。

CPU 控制环境由 `Dockerfile.ppu-control` 构建，经 Docker 官方 build-push action 发布；
配置、调度和汇总 jobs 按 digest 使用同一控制镜像。
预检查确认依赖版本、导入、launcher 和平台后端；checkpoint、Apex 等上游内部 API 的
调用兼容性由原始 UT/FT 验证，适配层不解析其内部方法签名或维护实现位置映射。

`.github/actions/ppu-build-cache/action.yml` 选择 registry BuildKit 依赖缓存：
PR 优先读自己的同指纹缓存，再读目标分支；PR/候选提交分别写独立缓存，main/dev 发布提交更新 baseline。
指纹由基础镜像 digest、平台和依赖构建输入决定；普通源码变化仍编译源码，但可以复用依赖层。
缓存存放于 SAIL GHCR。`ppu-populate-build-cache.yml` 可在 CPU 上预热，
不是每个 PR 的必需步骤，也不设置周期性预热。

## M890 golden

使用 `tests/functional_tests/test_cases/<model>/<case>/golden_values_dev_m890.json`。
配置默认复用同目录 `model_config.yaml`；只有保留平台参数差异时才提供 `model_config_m890.yaml`。
Git 管理 golden 版本，无需中央 baselines JSON 或 snapshot 脚本。

`m890_model_config()` 集中适配 launcher：默认 torchrun，已有五个 FT launcher case 保持原样。
历史 `_2nd.json` 只保留采样记录；ckpt-resume 比较本次两阶段输出，不等于验证故障注入恢复。
轻量观察、缺资产跳过均不计作数值通过；缺 golden 或比较失败不能静默通过。
数值比较（含性能 warmup 窗口和指标支持）只由上游 pytest 执行。适配层记录比较输入摘要与结果，
汇总检查结果绑定、重复次数和执行完整性，不重新执行数值比较，也不需要 checkout 被测源码。

## 最小验证

在 Python 3.12 CPU 环境安装 `ppu-control-tests.yml` 声明的依赖；不安装宿主机 GPU 环境。
改适配脚本先跑对应测试文件，合并前跑保留的关键回归：

```bash
python -m pytest -q -o addopts= .github/scripts/tests
```

上线后的手动诊断从 main 或 dev 调度，每次只选一个 case：

```bash
gh workflow run cicd-ppu.yml --repo flytiger-eco/Megatron-LM-for-sail --ref main \
  -f test_kind=functional -f functional_mode=assets -f functional_scope=all \
  -f functional_cases=gpt/gpt3_mcore_te_tp1_pp1_dist_optimizer_no_mmap_bin_files \
  -f functional_repeat=1 -f functional_timeout=15
```

资产通过后将 `functional_mode` 改为 `regression` 才申请 PPU；该 case 为 50 步，当前 worker 为单机 8 卡。
UT 单 bucket 使用 `test_kind=unit scope=full suite_family=nvidia-dev unit_bucket=tests/unit_tests/test_model_configs.py repeat=1`。
检查 UT `failed=0`；FT 检查 `numerical_validation=true`、`numeric_passed=1`、`numeric_failed=0`。
CPU 回归、assets 成功和镜像缓存命中都不代表训练精度或性能已验收。

### 采集 M890 Golden

在 Actions 的 `cicd-ppu.yml` 中选择目标分支 `main` 或 `dev`，将 `functional_capture_ref` 设为同一分支，
`functional_capture_sha` 填写该分支当前的完整 SHA。采集只接受有写权限的用户手动调度。
原先从 main 调度 dev 的命令需改用 `--ref dev`。如果分支在排队时前进，用新 SHA 重新发起采集。

使用 `test_kind=functional`、`functional_mode=regression`、`functional_repeat=1` 和
`functional_scope=L0` 或 `all`。默认批量采集只选本分支已有基准的可运行用例。
新用例须先有本分支启用的 recipe 和配置，再通过 `functional_cases=model/case` 明确指定。
恢复类用例还会检查恢复后的完整步数和两阶段数值。

下载 `ppu-m890-goldens`，核对 `provenance.json` 的来源分支、SHA、用例和 `complete`。
采集成功只代表候选值通过完整性检查。审核差异后，单独向来源分支提交 Golden PR。

运行摘要列出目标与控制提交、各阶段结果。先检查第一个失败的阶段，跳过的阶段没有执行。
仅已识别的基础设施故障允许在 case 剩余预算内重试；数值失败不靠重试或修改 golden 消除。
历史调试记录查 Git 历史和 Actions，不在这份维护说明中累积运行日志。
