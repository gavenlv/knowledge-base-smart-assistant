package errors

// 平台错误码文案表。
//
// 约定：
//   - 错误码只增不改。编号一旦发布即永久有效，语义变更必须分配新编号；
//   - Code 是面向用户的稳定标识，Message 是给用户的解释，Hint 是可执行的下一步；
//   - DocURL 指向该错误的权威文档，界面与 CLI 都直接使用它；
//   - 文案变更需要同步更新文档，否则会出现「界面说 A、文档说 B」的漂移。
//
// 本文件是错误码的唯一定义处。日志中输出 error_code=<Code>，便于与工单对齐。

// Domain 表示错误所属阶段。
type Domain string

const (
	DomainOnboarding Domain = "onboarding"
	DomainBuild      Domain = "build"
	DomainScan       Domain = "scan"
	DomainDeploy     Domain = "deploy"
	DomainNetwork    Domain = "network"
	DomainData       Domain = "data"
	DomainCompute    Domain = "compute"
)

// Entry 是一条错误码定义。
type Entry struct {
	Code    string
	Domain  Domain
	Message string
	Hint    string
	DocURL  string
}

const docBase = "https://docs.internal.example/paas"

// Registry 是全部错误码。按 code 升序排列，便于人工核对。
var Registry = []Entry{
	{
		Code:    "ERR_AUTH_1003",
		Domain:  DomainOnboarding,
		Message: "SSO 组未映射到租户角色",
		Hint:    "核对 IdP 组名与租户角色映射表，组名大小写与层级分隔符都需一致",
		DocURL:  docBase + "/onboarding/tenant-onboarding",
	},
	{
		Code:    "ERR_BUILD_1042",
		Domain:  DomainBuild,
		Message: "依赖拉取失败（私有 registry 凭证缺失或过期）",
		Hint:    "在构建日志中检索 401 / 403 / manifest unknown，确认 build.registryAuth 引用的凭证名已登记且未过期",
		DocURL:  docBase + "/build/build-pipeline",
	},
	{
		Code:    "ERR_SCAN_2207",
		Domain:  DomainScan,
		Message: "镜像扫描命中 Critical 漏洞，部署被阻断",
		Hint:    "查看扫描清单中第一条的修复版本：有修复则升级依赖，无修复则更换基础镜像或申请带到期日的豁免",
		DocURL:  docBase + "/scan/security-scan-gate",
	},
	{
		Code:    "ERR_DEPLOY_3105",
		Domain:  DomainDeploy,
		Message: "应用清单含未知字段或类型不符",
		Hint:    "错误信息中已给出字段路径与候选名；注意 deploy.strategy 为小驼峰 blueGreen，资源字段为 resources.requests.*",
		DocURL:  docBase + "/deploy/app-spec-and-values",
	},
	{
		Code:    "ERR_DEPLOY_3308",
		Domain:  DomainDeploy,
		Message: "就绪探针在超时窗口内未就绪，发布已回退",
		Hint:    "手动请求 deploy.readinessProbe.path 看返回码；探针只应检查进程自身健康，不要串联数据库等外部依赖",
		DocURL:  docBase + "/deploy/release-strategy",
	},
	{
		Code:    "ERR_NET_4021",
		Domain:  DomainNetwork,
		Message: "子域名已被占用",
		Hint:    "在控制台访问入口搜索该子域名的归属；子域名在租户内唯一，跨环境不共享",
		DocURL:  docBase + "/network/ingress-and-subdomain",
	},
	{
		Code:    "ERR_NET_4150",
		Domain:  DomainNetwork,
		Message: "出站目标不在允许清单",
		Hint:    "确认 network.egress.allow 中包含该域名或 CIDR；CIDR 需覆盖实际解析出的地址",
		DocURL:  docBase + "/network/egress-allowlist",
	},
	{
		Code:    "ERR_PG_5012",
		Domain:  DomainData,
		Message: "PG Maker 实例配额超限",
		Hint:    "统计该环境已有实例数是否等于配额；配额按环境计算，可申请提升",
		DocURL:  docBase + "/data/pg-maker",
	},
	{
		Code:    "ERR_IKS_6120",
		Domain:  DomainCompute,
		Message: "IKS 节点池资源不足，调度失败",
		Hint:    "查看事件中的 Insufficient cpu / Insufficient memory / untolerated taint，据此降请求值、补 tolerations 或申请扩容",
		DocURL:  docBase + "/compute/runtime-iks",
	},
	{
		Code:    "ERR_IVM_6201",
		Domain:  DomainCompute,
		Message: "IVM 镜像模板不受支持",
		Hint:    "核对模板名与版本是否在 IVM 支持列表内；自定义镜像需先提交平台做基线加固",
		DocURL:  docBase + "/compute/runtime-ivm",
	},
}

// Lookup 按错误码查定义。
func Lookup(code string) (Entry, bool) {
	for _, e := range Registry {
		if e.Code == code {
			return e, true
		}
	}
	return Entry{}, false
}
