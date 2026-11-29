#Requires -Version 7
<#
.SYNOPSIS
    一键校验 CrossRender：格式、lint、构建、分层约束、测试。

.DESCRIPTION
    逐段执行，第一个失败的步骤即中止并返回非零退出码，适合直接当提交前的门禁。

    **内核与插件的测试是分开的两步**：`core tests` 只跑 `renderer-core`，
    `mmd tests` 单独跑 `mmd`。渲染内核的验收只看内核自己的用例，
    它一旦依赖 mmd，就不再是"插件可替换"的内核了——`core has no mmd
    dependency` 这一步用 `cargo tree` 把这条约束钉住。

    脚本自己补齐两件事，避免"本机能跑、别人机器报错"：
      - 把 cargo 的 bin 目录放进 PATH
      - 清空 RUSTC_WRAPPER / CARGO_BUILD_RUSTC_WRAPPER，
        因为 ~/.cargo/config.toml 配了 sccache 包装，而 sccache 并非每台机器都装

.PARAMETER SkipTests
    只做格式、lint、构建、分层约束。画面回归需要可用的 Vulkan 适配器，
    在没有 GPU 的环境（CI 容器、纯远程机器）上用它跳过。

.PARAMETER UpdateGolden
    重新生成 tests/golden 下的基线图。改了着色之后才用，并应连同截图一起提交。
    只影响 `core tests`，MMD 的画面回归不在这里。

.EXAMPLE
    pwsh -File scripts/check.ps1

.EXAMPLE
    pwsh -File scripts/check.ps1 -UpdateGolden
#>
[CmdletBinding()]
param(
    [switch]$SkipTests,
    [switch]$UpdateGolden
)

$ErrorActionPreference = 'Stop'

$repo = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repo

$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
$env:RUSTC_WRAPPER = ''
$env:CARGO_BUILD_RUSTC_WRAPPER = ''

$steps = @(
    @{ Name = 'fmt'; Run = { cargo fmt --all --check } }
    @{ Name = 'clippy'; Run = { cargo clippy --workspace --all-targets -- -D warnings } }
    @{ Name = 'build'; Run = { cargo build --workspace } }
    @{
        Name = 'core has no mmd dependency'
        Run  = {
            # 内核的依赖图里出现 mmd，就说明分层破了：内核不能靠插件才能测。
            $tree = cargo tree -p renderer-core -e normal,dev,build --prefix none 2>&1 | Out-String
            if ($tree -match '(?m)^\s*mmd\s+v') {
                Write-Host 'renderer-core depends on mmd; kernel tests must stay plugin-free' -ForegroundColor Red
                $global:LASTEXITCODE = 1
            } else {
                Write-Host 'renderer-core builds without mmd' -ForegroundColor Green
                $global:LASTEXITCODE = 0
            }
        }
    }
)
if (-not $SkipTests) {
    # 两步分开跑：内核的用例只验证内核，MMD 的用例出了问题也不会牵连内核门禁。
    $steps += @{ Name = 'core tests'; Run = { cargo test -p renderer-core } }
    $steps += @{ Name = 'mmd tests'; Run = { cargo test -p mmd } }
}

if ($UpdateGolden) {
    $env:UPDATE_GOLDEN = '1'
    Write-Host 'golden baselines will be regenerated' -ForegroundColor Yellow
}

$failed = @()
foreach ($step in $steps) {
    Write-Host ''
    Write-Host "==> $($step.Name)" -ForegroundColor Cyan
    $started = Get-Date
    & $step.Run
    $code = $LASTEXITCODE
    $seconds = [math]::Round(((Get-Date) - $started).TotalSeconds, 1)
    if ($code -ne 0) {
        Write-Host "<== $($step.Name) failed (exit $code, ${seconds}s)" -ForegroundColor Red
        $failed += $step.Name
        break
    }
    Write-Host "<== $($step.Name) ok (${seconds}s)" -ForegroundColor Green
}

Write-Host ''
if ($failed.Count -gt 0) {
    Write-Host "check failed: $($failed -join ', ')" -ForegroundColor Red
    exit 1
}

Write-Host 'check passed' -ForegroundColor Green
exit 0
