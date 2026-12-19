#Requires -Version 7.2
# Compare the same local chat requests across separate server processes.
# The 20 function descriptions are synthetic. No functions are executed.
param(
    [ValidateSet('none','draft-mtp','draft-dflash2','ngram-mod','auto','block','hybrid','hybrid-block','dflash-block')]
    [string[]]$Modes = @('none','draft-mtp','auto','block'),
    [ValidateRange(0.0,2.0)][double]$Temperature = 1.05,
    [ValidateRange(2,4096)][int]$MaxTokens = 192,
    [ValidatePattern('^[A-Za-z0-9_-]+$')][string]$Tag = 'compare',
    [int[]]$Seeds = @(41,42,43),
    [ValidateRange(1,65535)][int]$Port = 19439
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$exe = (Resolve-Path (Join-Path $root 'target\release\bareback.exe')).Path
$endpoint = "http://127.0.0.1:$Port/v1/chat/completions"
$names = @(
    "get_ticket","list_labels","search_titles","read_milestone","summarize_changes",
    "get_release","find_branch","read_project","read_notes","list_projects",
    "review_task","lookup_task","list_assignees","lookup_label","read_events",
    "list_files","find_folder","lookup_report","find_issue","list_releases"
)
$tools = foreach($name in $names) {
    [ordered]@{
        type='function'
        function=[ordered]@{
            name=$name
            description="Read matching project records with $name. Return a structured list of entries, filtered by the provided project and reference. This operation only returns previously published entries."
            parameters=[ordered]@{
                type='object'
                properties=[ordered]@{
                    project=[ordered]@{type='string';description='The full project name.'}
                    reference=[ordered]@{type='string';description='The identifier of the requested record.'}
                }
                required=@('project','reference')
                additionalProperties=$false
            }
        }
    }
}
$system = @{
    role='system'
    content='You are a helpful project assistant. When a task is an independent reasoning or coding exercise, answer directly. When asked for a project record, use exactly the requested tool.'
}
$prompts=@(
 "Use get_ticket to look up record Q-432 in project cobalt.",
 "Write a Rust function that merges two sorted slices of integers. Explain your choice of algorithm briefly. Don't call a tool.",
 "A shop applies a 20 percent discount, then a coupon for 17 dollars. The final price is 159 dollars. What was the original price? Only output the number.",
 "Explain why an LRU cache can perform poorly on cyclic access. Include a small example. Do not call a tool.",
 "Use search_titles for reference ABC-611, project shared.",
 "Implement a short TypeScript function to group task records by their status. Use a Map, and give a usage example."
)

function Invoke-BenchmarkChat([string]$Question, [int]$Seed, [string]$Method) {
    $job = @{
        model='qwen4-35b-a3b'
        tools=$tools
        tool_choice='auto'
        temperature=$Temperature
        top_k=20
        top_p=0.95
        reasoning_effort='high'
        max_completion_tokens=$MaxTokens
        cache_prompt=$true
        messages=@($system,@{role='user';content=$Question})
        seed=$Seed
        rejection_sample_method=$Method
    }
    $body = [Text.Encoding]::UTF8.GetBytes(($job | ConvertTo-Json -Depth 20 -Compress))
    Invoke-RestMethod -Uri $endpoint -Method Post -ContentType 'application/json; charset=utf-8' -Body $body -TimeoutSec 120
}

$baseline = @{}
foreach ($mode in $Modes) {
    $method = if ($mode -like '*block') {'block'} else {'standard'}
    $spec = if ($mode -eq 'block') {'auto'} elseif ($mode -eq 'hybrid-block') {'hybrid'} elseif ($mode -eq 'dflash-block') {'draft-dflash2'} else {$mode}
    $log = Join-Path $root "target/$Tag-$mode.log"
    $server = Start-Process -FilePath $exe -ArgumentList '--port',$Port,'--spec',$spec -PassThru -WindowStyle Hidden -RedirectStandardError $log
    try {
        for ($i=0; $i -lt 180; $i++) {
            if ($server.HasExited) {throw "Startup failed. See $log"}
            if (Select-String -LiteralPath $log -Pattern 'Ready on' -Quiet) {break}
            Start-Sleep -Milliseconds 500
        }
        if ($i -ge 180) {throw "Startup timeout. See $log"}
        if ($spec -in @('auto','hybrid') -and !(Select-String -LiteralPath $log -Pattern 'DFlash2 loaded = true' -Quiet)) {
            throw 'The DFlash2 comparison requires the local draft file.'
        }
        $null = Invoke-BenchmarkChat 'Say Hi' 42 $method
        $expectedLines = 1
        $count = 0
        $elapsed = 0.0
        $rows = foreach ($seed in $Seeds) {
            for ($case=0; $case -lt $prompts.Length; $case++) {
                $response = Invoke-BenchmarkChat $prompts[$case] $seed $method
                $choice = $response.choices[0]
                $msg = $choice.message
                $text = @($msg.reasoning_content,$msg.content,$msg.tool_calls.function,$choice.finish_reason) | ConvertTo-Json -Depth 10 -Compress
                $hash = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes($text)))
                if ($method -eq 'standard') {
                    $key = "$case/$seed"
                    if ($baseline.ContainsKey($key) -and $baseline[$key] -ne $hash) {throw "Output mismatch in $mode for $key"}
                    $baseline[$key] = $hash
                }
                $expectedLines++
                for ($attempt=0; $attempt -lt 100; $attempt++) {
                    $lines = @(Select-String -LiteralPath $log -Pattern 'decode tokens/s$')
                    if ($lines.Count -eq $expectedLines) {break}
                    Start-Sleep -Milliseconds 20
                }
                if ($lines.Count -ne $expectedLines) {throw "Missing timing in $log"}
                $timing = $lines[-1].Line
                if ($timing -notmatch '(\d+) generated, first token ([0-9.]+)s, .*? ([0-9.]+) decode tokens/s' -or
                    [int]$Matches[1] -ne $response.usage.completion_tokens) {throw "Missing timing in $log"}
                $tokens = [int]$Matches[1]
                $rate = [double]$Matches[3]
                if ($tokens -gt 1) {
                    $count += $tokens - 1
                    $elapsed += ($tokens - 1) / $rate
                }
                [pscustomobject]@{
                    mode=$mode; case=$case; seed=$seed; input=$response.usage.prompt_tokens
                    cached=$response.usage.prompt_tokens_details.cached_tokens; generated=$tokens
                    first_seconds=[double]$Matches[2]; decode_tps=$rate; hash=$hash; finish=$choice.finish_reason
                }
            }
        }
        if ($elapsed -le 0) {throw "No decoded tokens after first tokens in $mode"}
        $rows | Export-Csv -LiteralPath (Join-Path $root "target/$Tag-$mode.csv")
        [pscustomobject]@{mode=$mode; requests=$rows.Count; post_first_tokens=$count; decode_tps=[math]::Round($count / $elapsed, 1)}
    } finally {
        if (!$server.HasExited) {$server.Kill(); $server.WaitForExit()}
    }
}
