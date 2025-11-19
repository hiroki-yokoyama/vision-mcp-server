Param(
    [string]$ConfigPath = "config/server.toml",
    [ValidateSet("stdio", "sse", "streamable-http")]
    [string]$Transport = "streamable-http",
    [switch]$EnableVerbose,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$AdditionalArgs
)

$env:PYTHONPATH = "${PSScriptRoot}\.."
$python = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    $python = "python"
}

$arguments = @("-m", "vision_mcp.mcp_server", "--config", $ConfigPath, "--transport", $Transport)
if ($EnableVerbose) {
    $arguments += "--verbose"
}
if ($AdditionalArgs) {
    $arguments += $AdditionalArgs
}

& $python @arguments
