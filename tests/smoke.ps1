param([switch]$Mtp)
$ErrorActionPreference='Stop'
$uri='http://127.0.0.1:19437'
$exe=(Resolve-Path .\target\release\bareback.exe).Path
$serverArgs=@('--port','19437')
if($Mtp){$serverArgs+='--mtp'}
$server=Start-Process -FilePath $exe -ArgumentList $serverArgs -PassThru -WindowStyle Hidden -RedirectStandardError .\target\server.log
try {
for($i=0;$i -lt 100;$i++){
 if($server.HasExited){throw 'Startup failed'}
 if(Select-String -LiteralPath .\target\server.log -Pattern 'Ready on' -Quiet){break}
 Start-Sleep -Seconds 1
}
$hasDraft=Select-String -LiteralPath .\target\server.log -Pattern 'DFlash2 loaded = true' -Quiet
$modes=@('none','ngram-mod','auto')
if($hasDraft){$modes+='draft-dflash2'}
if($Mtp){$modes+='draft-mtp'}
if($Mtp -and $hasDraft){$modes+='hybrid'}
function Invoke-LocalChat($prompt,$tokens,$stream=$false){
 $body=@{model='qwen4-35b-a3b';temperature=0;messages=@(@{role='user';content=$prompt});max_tokens=$tokens;stream=$stream;stream_options=@{include_usage=$true}} | ConvertTo-Json -Depth 5 -Compress
 Invoke-RestMethod -Uri "$uri/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 180
}
$health=Invoke-RestMethod "$uri/health"
if ($health.status -ne 'ok' -or $health.context_length -ne 262144){throw 'Context or health mismatch'}
Invoke-RestMethod "$uri/v1/models" | ConvertTo-Json
nvidia-smi --query-gpu=memory.used,memory.free --format=csv
$a=Invoke-LocalChat 'What is the capital of France? Answer in one word.' 16
if ($a.choices[0].message.content -ne "Paris"){throw "Unexpected capital"}
$a | ConvertTo-Json -Depth 6
$b=Invoke-LocalChat 'Count from 1 to 100, separated by commas.' 96
$b | ConvertTo-Json -Depth 6
$c=Invoke-LocalChat 'What is 13 times 7? Only output the number.' 16 $true
$c
if (-not $c.Contains('data: [DONE]') -or -not $c.Contains('"finish_reason":"stop"')){throw 'Bad stream'}
$question='Calculate 127 times 83 minus 59. Return only the final integer.'
$job=@{model='qwen4-35b-a3b';temperature=0;messages=@(@{role='user';content=$question});reasoning_effort='low';max_completion_tokens=1024}
$normal=Invoke-RestMethod "$uri/v1/chat/completions" -Method Post -ContentType application/json -Body ($job|ConvertTo-Json -Depth 6)
$job.Remove('reasoning_effort')
$job.chat_template_kwargs=@{enable_thinking=$true;reasoning_effort='low'}
$job.stream=$true
$job.stream_options=@{include_usage=$true}
$streamed=Invoke-RestMethod "$uri/v1/chat/completions" -Method Post -ContentType application/json -Body ($job|ConvertTo-Json -Depth 6)
$chunks=@($streamed -split "\n" | Where-Object { $_ -like 'data: {*' } | ForEach-Object {$_.Substring(6) | ConvertFrom-Json})
$answer=($chunks|ForEach-Object {$_.choices.delta.content}) -join ''
$thought=($chunks|ForEach-Object {$_.choices.delta.reasoning_content}) -join ''
if (!$thought -or $answer -ne $normal.choices[0].message.content -or $thought -ne $normal.choices[0].message.reasoning_content -or $chunks[-1].usage.completion_tokens_details.reasoning_tokens -le 0){throw 'Thinking stream mismatch'}
$long=Invoke-LocalChat ('Remember the unique access word is pineapple. '+('blue sky. '*1050)+'What was the unique access word? Answer in one word.') 24 $true
$retrieved=($long -split "\n" | Where-Object { $_ -like 'data: {*' } | ForEach-Object {($_.Substring(6) | ConvertFrom-Json).choices.delta.content}) -join ''
if ($retrieved -notmatch 'pineapple' -or !$long.Contains('data: [DONE]')){throw 'Long prompt did not complete'}
# Like llama-server, a stream stays silent while the prompt is read and ends
# with a speed report: clients time an answer from its first byte.
Add-Type -AssemblyName System.Net.Http
$silent=@{model='qwen4-35b-a3b';temperature=0;max_tokens=8;stream=$true;cache_prompt=$false;messages=@(@{role='user';content=('green field. '*1050)+'Reply with one word.'})} | ConvertTo-Json -Depth 5
$http=[System.Net.Http.HttpClient]::new()
$post=[System.Net.Http.HttpRequestMessage]::new('Post',"$uri/v1/chat/completions")
$post.Content=[System.Net.Http.StringContent]::new($silent,[Text.Encoding]::UTF8,'application/json')
$watch=[Diagnostics.Stopwatch]::StartNew()
$opened=$http.SendAsync($post,[System.Net.Http.HttpCompletionOption]::ResponseHeadersRead).Result
$head=$watch.Elapsed.TotalMilliseconds
$events=@($opened.Content.ReadAsStringAsync().Result -split "\n" | Where-Object { $_ -like 'data: {*' } | ForEach-Object {$_.Substring(6) | ConvertFrom-Json})
$speed=$events[-1].timings
$http.Dispose()
if ($events[0].choices[0].delta.role -ne 'assistant' -or $speed.prompt_n -lt 1000 -or $speed.predicted_per_second -le 0 -or $head -lt $speed.prompt_ms){throw 'Stream opened before the prompt was read'}
try{Invoke-LocalChat 'x' 262144;throw 'Exceeded context'}catch{if($_.Exception.Response.StatusCode.value__ -ne 400){throw}}
$payload=@{model='qwen4-35b-a3b';temperature=0.7;seed=42;max_tokens=32;messages=@(@{role='user';content='Write a short poem about the sea.'})}|ConvertTo-Json -Depth 4
$first=Invoke-RestMethod "$uri/v1/chat/completions" -Method Post -ContentType application/json -Body $payload
$second=Invoke-RestMethod "$uri/v1/chat/completions" -Method Post -ContentType application/json -Body $payload
if (!$first.choices[0].message.content -or $first.choices[0].message.content -ne $second.choices[0].message.content){throw 'Sampling failed'}
$first.choices[0].message.content
$d=Invoke-LocalChat 'What is the capital of France? Answer in one word.' 16
if($d.choices[0].message.content -ne $a.choices[0].message.content){throw 'state leak'}
$d.choices[0].message.content
foreach ($prompt in @(
  'Write a C++ function for binary search on a sorted array. Include tests.',
  'Repeat this text exactly five times: The quick brown fox jumps over the lazy dog, then decides to stop for tea.'
)){
  foreach ($mode in $modes){
    $body=@{model='qwen4-35b-a3b';temperature=0;max_tokens=112;messages=@(@{role='user';content=$prompt});speculative=$mode} | ConvertTo-Json -Depth 4 -Compress
    $response=Invoke-RestMethod "$uri/v1/chat/completions" -Method Post -ContentType application/json -Body $body
    $text=$response.choices[0].message.content
    if (!$text) {throw "No text in $mode"}
    if ($mode -eq 'none') {$reference=$text}
    if ($text -cne $reference) {throw "Speculative output mismatch in $mode"}
    Write-Output "$mode matched greedy output"
  }
}
if($Mtp){
  # Exercise shifted MTP KV across the sparse attention boundary, exact
  # prefix reuse, and a switch back to scalar verification.
  $job=@{model='qwen4-35b-a3b';temperature=1.05;seed=42;reasoning_effort='high';max_tokens=64;messages=@(@{role='user';content=(('blue sky. '*740)+'Write a binary search in Rust.')})}
  $previousMode=$null
  $replayModes=@('none','draft-mtp','draft-mtp')
  if($hasDraft){$replayModes+=@('hybrid','hybrid','draft-mtp')}
  $replayModes+='none'
  foreach ($mode in $replayModes){
    $job.speculative=$mode
    $response=Invoke-RestMethod "$uri/v1/chat/completions" -Method Post -ContentType application/json -Body ($job|ConvertTo-Json -Depth 6 -Compress) -TimeoutSec 120
    $used=$response.usage.prompt_tokens_details.cached_tokens
    $total=$response.usage.prompt_tokens
    $actual=$response.choices[0].message | ConvertTo-Json -Depth 8 -Compress
    if($total -le 2052){throw 'Missing long MTP prompt'}
    if($mode -eq 'none' -and !$previousMode){$scalar=$actual}
    if($actual -cne $scalar){throw "MTP replay mismatch in $mode"}
    $reuse=$previousMode -in @('hybrid','draft-mtp') -and $mode -in @('hybrid','draft-mtp')
    if(($reuse -and $used -ne $total) -or (!$reuse -and $used -ne 0)){throw "MTP prefix mismatch in $mode"}
    $previousMode=$mode
  }
  if(!(Select-String -LiteralPath .\target\server.log -Pattern 'MTP [1-9]\d*/[1-9]' -Quiet)){throw 'No native proposals accepted'}
  Write-Output 'Native MTP sparse attention and cache checks passed'
}
# Compare unmasked sampling across scalar and speculative graphs.
foreach ($k in @(1,7,20,32)) {
  foreach ($mode in $modes) {
    $job=@{model='qwen4-35b-a3b';temperature=1.05;top_p=0.95;top_k=$k;seed=1234;cache_prompt=$false;max_tokens=64;messages=@(@{role='user';content='Write a C++ binary search function with comments.'});speculative=$mode}
    $response=Invoke-RestMethod -Uri "$uri/v1/chat/completions" -Method Post -ContentType application/json -Body ($job|ConvertTo-Json -Depth 6 -Compress) -TimeoutSec 120
    $text=$response.choices[0].message.content
    if ($mode -eq 'none') { $reference=$text }
    if (!$text -or $text -cne $reference) {throw "Unmasked sampling mismatch in $mode at k=$k"}
  }
  Write-Output "Unmasked sampling passed at k=$k"
}
# A seed must consume exactly one draw per sampled target token even when
# verification rejects candidates or crosses from thinking into a grammar.
$schema=@{type='object';properties=@{city=@{type='string';enum=@('Paris','London','Berlin')};country=@{type='string'}};required=@('city','country');additionalProperties=$false}
foreach ($case in @('json','json09','tool','tool09')){
  $kind=$case -replace '09$',''
  $job=@{model='qwen4-35b-a3b';temperature=1.05;seed=42;max_completion_tokens=512;messages=@(@{role='user';content='Give the capital city of France and the country.'})}
  if($case.EndsWith('09')){
    $job.temperature=0.9
    $job.reasoning_effort='high'
    $job.cache_prompt=$false
  }
  if($kind -eq 'json'){
    $job.reasoning_effort='high'
    $job.chat_template_kwargs=@{enable_thinking=$true;reasoning_effort='high'}
    $job.response_format=@{type='json_schema';json_schema=@{name='location';strict=$true;schema=$schema}}
  }else{
    $job.tools=@(@{type='function';function=@{name='location';parameters=$schema;strict=$true}})
    $job.tool_choice='required'
    $job.parallel_tool_calls=$false
  }
  foreach ($mode in $modes){
    $job.speculative=$mode
    $resp=Invoke-RestMethod "$uri/v1/chat/completions" -Method Post -ContentType application/json -Body ($job|ConvertTo-Json -Depth 16 -Compress) -TimeoutSec 120
    $msg=$resp.choices[0].message
    if ($kind -eq 'json'){
      $data=$msg.content
    }else{
      if ($resp.choices[0].finish_reason -ne 'tool_calls' -or $msg.tool_calls[0].function.name -ne 'location'){throw 'Missing function call'}
      $data=$msg.tool_calls[0].function.arguments
    }
    if (!$data -or !($data|ConvertFrom-Json).country){throw "Invalid $kind output"}
    $actual=@($msg.reasoning_content,$data,$resp.usage.completion_tokens)|ConvertTo-Json -Compress
    if ($mode -eq 'none'){$expected=$actual}
    if ($actual -cne $expected){throw "Seeded $kind mismatch in $mode"}
    Write-Output "$mode matched seeded $kind output at temperature $($job.temperature)"
  }
  if ($hasDraft -and $case.EndsWith('09') -and $env:BAREBACK_GPU_ACCEPT -ne '0') {
    # The block sampler consumes extra random numbers. Check its own
    # seeded replay across a grammar boundary with explicit DFlash2.
    $job.speculative='draft-dflash2'
    $job.rejection_sample_method='block'
    $body=$job|ConvertTo-Json -Depth 16 -Compress
    foreach($iteration in 1..2) {
      $response=Invoke-RestMethod "$uri/v1/chat/completions" -Method Post -ContentType application/json -Body $body -TimeoutSec 120
      $msg=$response.choices[0].message
      $content=if ($kind -eq 'tool') {
        if($response.choices[0].finish_reason -ne 'tool_calls' -or $msg.tool_calls[0].function.name -ne 'location'){throw 'Missing sampled tool call'}
        $msg.tool_calls[0].function.arguments
      } else { $msg.content }
      $location=$content|ConvertFrom-Json
      if ($location.city -ne 'Paris' -or $location.country -ne 'France'){throw "Incorrect block $kind output"}
      $result=@($msg.reasoning_content,$content,$response.usage.completion_tokens)|ConvertTo-Json -Compress
      if($iteration -eq 1){$firstBlock=$result}
      elseif($result -cne $firstBlock){throw "Unstable seeded block $kind"}
    }
    if($Mtp){
      $job.speculative='hybrid'
      $reply=Invoke-RestMethod "$uri/v1/chat/completions" -Method Post -ContentType application/json -Body ($job|ConvertTo-Json -Depth 16 -Compress) -TimeoutSec 120
      $msg=$reply.choices[0].message
      $content=if($kind -eq 'json'){$msg.content}else{
        if($reply.choices[0].finish_reason -ne 'tool_calls' -or $msg.tool_calls[0].function.name -ne 'location'){throw 'Hybrid missed required tool call'}
        $msg.tool_calls[0].function.arguments
      }
      $location=$content | ConvertFrom-Json
      if($location.city -ne 'Paris' -or $location.country -ne 'France'){throw "Incorrect hybrid $kind output"}
      Write-Output "Hybrid block sampling $kind checks passed"
    }
    Write-Output "Block sampling $kind checks passed"
  }
}
function Test-PrefixRequest([string]$question,[bool]$enabled){
  $body=@{model='qwen4-35b-a3b';temperature=0;cache_prompt=$enabled;max_tokens=30;messages=@(
    @{role='system';content=('Answer with a capital city. '*45)},
    @{role='user';content=$question})}
  Invoke-RestMethod "$uri/v1/chat/completions" -Method Post -ContentType application/json -Body ($body|ConvertTo-Json -Depth 6)
}
$a=Test-PrefixRequest 'What is the capital of France?' $true
$b=Test-PrefixRequest 'What is the capital of France?' $true
$c=Test-PrefixRequest 'What is the capital of Germany?' $true
$d=Test-PrefixRequest 'What is the capital of Germany?' $false
if($a.usage.prompt_tokens_details.cached_tokens -ne 0 -or $b.usage.prompt_tokens_details.cached_tokens -ne $b.usage.prompt_tokens -or
   $c.usage.prompt_tokens_details.cached_tokens -le 0 -or $c.usage.prompt_tokens_details.cached_tokens -ge $c.usage.prompt_tokens -or
   $d.usage.prompt_tokens_details.cached_tokens -ne 0 -or $a.choices[0].message.content -cne $b.choices[0].message.content -or
   $c.choices[0].message.content -cne $d.choices[0].message.content -or $c.choices[0].message.content -notmatch 'Berlin'){
   throw 'Prefix cache mismatch'
}
Write-Output 'Exact, partial and disabled cache checks passed'
$initial=Test-PrefixRequest 'What is the capital of France?' $true
$more=@{model='qwen4-35b-a3b';temperature=0;max_tokens=30;messages=@(
    @{role='system';content=('Answer with a capital city. '*45)},
    @{role='user';content='What is the capital of France?'},
    @{role='assistant';content='Paris'},
    @{role='user';content='What is the capital of Japan?'})}
$growing=Invoke-RestMethod "$uri/v1/chat/completions" -Method Post -ContentType application/json -Body ($more|ConvertTo-Json -Depth 6)
$more.cache_prompt=$false
$cold=Invoke-RestMethod "$uri/v1/chat/completions" -Method Post -ContentType application/json -Body ($more|ConvertTo-Json -Depth 6)
if($growing.usage.prompt_tokens_details.cached_tokens -le 0 -or $growing.choices[0].message.content -cne $cold.choices[0].message.content -or $cold.choices[0].message.content -notmatch 'Tokyo'){throw 'Growing history mismatch'}
Write-Output 'Growing history checks passed'
# Change an early turn. Only the template and system message still match.
$more.cache_prompt=$true
$more.messages[1].content=('an unrelated word '*80)+' What is the capital of France?'
$null=Invoke-RestMethod "$uri/v1/chat/completions" -Method Post -ContentType application/json -Body ($more|ConvertTo-Json -Depth 6)
$fresh=Test-PrefixRequest 'What is the capital of Italy?' $true
$raw=Test-PrefixRequest 'What is the capital of Italy?' $false
if($fresh.usage.prompt_tokens_details.cached_tokens -lt 64 -or $fresh.choices[0].message.content -cne $raw.choices[0].message.content){throw 'Diverging prompt reused the wrong state'}
Write-Output 'Diverging history checks passed'
if($hasDraft -and $env:BAREBACK_GPU_ACCEPT -ne '0' -and $env:BAREBACK_AUTO_BLOCK -ne '0'){
    $ask=@{model='qwen4-35b-a3b';temperature=1.05;max_tokens=128;tool_choice='auto';tools=@(@{type='function';function=@{name='location';parameters=$schema;strict=$true}});messages=@(@{role='user';content='Call the location function with city Paris and country France.'})}
    $auto=Invoke-RestMethod "$uri/v1/chat/completions" -Method Post -ContentType application/json -Body ($ask|ConvertTo-Json -Depth 16 -Compress)
    if($auto.choices[0].finish_reason -ne 'tool_calls' -or ($auto.choices[0].message.tool_calls[0].function.arguments|ConvertFrom-Json).city -ne 'Paris'){throw 'Auto block tool call failed'}
    if(!((Get-Content .\target\server.log -Tail 7) -match 'tools=true, block=true')){throw 'No automatic block sampling'}
    Write-Output 'Automatic block tool checks passed'
}
# Overlapping requests advance as parallel streams. Each must match the
# answer to the same request alone, seeded sampling and a prompt above the
# sparse attention boundary included.
if($env:BAREBACK_STREAMS -ne '1'){
    Add-Type -AssemblyName System.Net.Http
    $client=[System.Net.Http.HttpClient]::new()
    $client.Timeout=[TimeSpan]::FromSeconds(180)
    $bodies=@(
        @{temperature=0;content='Explain how a hash map handles collisions.'},
        @{temperature=0;content='Write a Python function that merges two sorted lists.'},
        @{temperature=0.8;content='Write a short poem about the sea.'},
        @{temperature=0;content=('blue sky. '*1050)+'Which two words did I repeat?'}
    ) | ForEach-Object { @{model='qwen4-35b-a3b';temperature=$_.temperature;seed=7;max_tokens=96;speculative='none';messages=@(@{role='user';content=$_.content})} | ConvertTo-Json -Depth 5 -Compress }
    $single=$bodies | ForEach-Object { (Invoke-RestMethod "$uri/v1/chat/completions" -Method Post -ContentType application/json -Body $_ -TimeoutSec 180).choices[0].message.content }
    $tasks=$bodies | ForEach-Object { $client.PostAsync("$uri/v1/chat/completions",[System.Net.Http.StringContent]::new($_,[Text.Encoding]::UTF8,'application/json')) }
    [Threading.Tasks.Task]::WaitAll([Threading.Tasks.Task[]]$tasks)
    for($i=0;$i -lt $bodies.Count;$i++){
        $text=($tasks[$i].Result.Content.ReadAsStringAsync().Result | ConvertFrom-Json).choices[0].message.content
        if(!$text -or $text -cne $single[$i]){throw "Parallel stream $i differs from the single request"}
    }
    if(!(Select-String -LiteralPath .\target\server.log -Pattern 'shared=true' -Quiet)){throw 'Requests did not share passes'}
    Write-Output 'Parallel stream checks passed'
}
} finally {
 Get-Content .\target\server.log
 if(-not $server.HasExited){$server.Kill()}
 $server.WaitForExit()
}
