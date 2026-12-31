# Task Scheduler setup script for MAR (16 tasks under \keiba\)
#
# How to run:
#   Double-click bat\Deploy\setup_task_scheduler.bat
#   (it bypasses the execution policy for this run; this script then re-launches
#    itself as Administrator)
#
#   Do NOT use right-click -> "Run with PowerShell": with the default Restricted
#   execution policy the script is blocked and the window closes immediately.
#
# The window stays open at the end so you can read the result.
#
# All tasks run through scripts\run_task_with_notify.py, which executes the bat,
# sends Gmail notifications on start / finish, and saves logs to logs\tasks\.
#
# NOTE: keep this file ASCII-only. Windows PowerShell 5.1 reads BOM-less files
# as Shift-JIS, and non-ASCII text can break parsing.

$root = "C:\keiba_ai\keiba_ai_ver3.0"

function Wait-AndExit([int]$code) {
    Write-Output ""
    Read-Host "Press Enter to close"
    exit $code
}

# --- Re-launch as Administrator if needed ---
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$isAdmin = ([Security.Principal.WindowsPrincipal]$identity).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) {
    Write-Output "Not running as Administrator. Re-launching elevated..."
    try {
        Start-Process powershell.exe -Verb RunAs -ArgumentList `
            "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`"" -ErrorAction Stop
    } catch {
        Write-Output "ERROR: could not elevate (UAC was cancelled?): $_"
        Wait-AndExit 1
    }
    exit 0
}

$user = $env:USERNAME   # current user (auto-detected; no change needed on a new PC)
Write-Output "user  : $user"

# Python executable: always register with a full path.
# Python is often only on the *user* PATH, so an elevated PowerShell may not find
# it via Get-Command. Fall back to the per-user default install location.
$python = (Get-Command python -ErrorAction SilentlyContinue |
    Where-Object { $_.Source -notlike "*\WindowsApps\*" } | Select-Object -First 1).Source
if (-not $python) {
    $python = Get-ChildItem "$env:LOCALAPPDATA\Programs\Python\Python3*\python.exe" -ErrorAction SilentlyContinue |
        Sort-Object FullName -Descending | Select-Object -First 1 -ExpandProperty FullName
}
if (-not $python) {
    Write-Output "ERROR: python.exe not found. Set `$python manually in this script."
    Wait-AndExit 1
}
Write-Output "python: $python"
Write-Output ""

# --- Remove all stale tasks under \keiba\ ---
Get-ScheduledTask -TaskPath "\keiba\" -ErrorAction SilentlyContinue | ForEach-Object {
    Unregister-ScheduledTask -TaskName $_.TaskName -TaskPath "\keiba\" -Confirm:$false -ErrorAction SilentlyContinue
}

# --- Remove legacy root-folder tasks (old PC registered these outside \keiba\) ---
# keiba_refresh_prev_day_odds is intentionally NOT re-created: generate_daily_preview
# already runs run_refresh_prev_day_odds.py as its first step at the same time.
foreach ($t in @("KeibaTrend_Daily_Mon", "KeibaTrend_Daily_Sat", "KeibaTrend_Daily_Sun", "keiba_refresh_prev_day_odds")) {
    Get-ScheduledTask -TaskPath "\" -TaskName $t -ErrorAction SilentlyContinue |
        Unregister-ScheduledTask -Confirm:$false -ErrorAction SilentlyContinue
}

# create logs directory
New-Item -ItemType Directory -Force -Path "$root\logs\tasks" | Out-Null

$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType S4U -RunLevel Highest

# Task Scheduler execution time limit (hours). Default 2h.
# The notify wrapper gets its own timeout 10 minutes shorter, so that it can stop
# the bat itself and send a "timeout" mail. (If Task Scheduler kills the task at
# its limit, the wrapper dies too and no finish mail is sent.)
function New-Settings([int]$hours) {
    New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -StartWhenAvailable -WakeToRun -ExecutionTimeLimit (New-TimeSpan -Hours $hours)
}

# action: run the bat through the notify wrapper
function New-NotifyAction([string]$name, [string]$batRel, [int]$hours) {
    $timeoutMin = $hours * 60 - 10
    New-ScheduledTaskAction -Execute $python `
        -Argument "`"$root\scripts\run_task_with_notify.py`" $name `"$root\bat\$batRel`" --timeout-min $timeoutMin" `
        -WorkingDirectory $root
}

$expected = @()
$failed = @()

# register one task under \keiba\ (output suppressed; failures collected)
function Add-KeibaTask([string]$name, [string]$batRel, $triggers, [int]$Hours = 2) {
    $script:expected += $name
    try {
        Register-ScheduledTask -TaskName $name -TaskPath "\keiba\" `
            -Action (New-NotifyAction $name $batRel $Hours) -Trigger $triggers `
            -Principal $principal -Settings (New-Settings $Hours) `
            -Force -ErrorAction Stop | Out-Null
        Write-Output ("  OK    {0} (limit {1}h)" -f $name, $Hours)
    } catch {
        $script:failed += $name
        Write-Output ("  FAIL  {0}: {1}" -f $name, $_.Exception.Message)
    }
}

function W([string]$day, [string]$at) { New-ScheduledTaskTrigger -Weekly -DaysOfWeek $day -At $at }

Write-Output "Registering tasks under \keiba\ ..."

# 1. weekly_update: Wed 00:30 (6h: step 1 alone takes ~1h45m on this laptop)
Add-KeibaTask "weekly_update" "Datasets\update_weekly.bat" (W Wednesday "00:30") -Hours 6
# 2. weekly_schedule: Thu 20:00 (schedule + weekend HTML, then weekend preview column)
Add-KeibaTask "weekly_schedule" "MakeHTML\update_weekly_schedule.bat" (W Thursday "20:00")
# 3. make_html_prev_day: Fri 18:00 + Sat 16:00 + Sun 16:00 + Mon 16:00
#    (Sun/Mon are for Monday/Tuesday races; it does nothing when the next day has no races.
#     Without it, Monday race cards have no MAR-val base and MAR/MAR-hit stay empty.)
Add-KeibaTask "make_html_prev_day" "MakeHTML\make_html_prev_day.bat" @((W Friday "18:00"), (W Saturday "16:00"), (W Sunday "16:00"), (W Monday "16:00"))
# 4. post_today_race: Sat 09:00 + Sun 09:00 (long-running live loop)
Add-KeibaTask "post_today_race" "TodayRace\post_today_race.bat" @((W Saturday "09:00"), (W Sunday "09:00")) -Hours 14
# 5. post_today_race_mon: Mon 09:00 (long-running live loop)
Add-KeibaTask "post_today_race_mon" "TodayRace\post_today_race.bat" (W Monday "09:00") -Hours 14
# 6. today_race_returns: Sat 18:00 + Sun 18:00
Add-KeibaTask "today_race_returns" "TodayRace\today_race_rerturns.bat" @((W Saturday "18:00"), (W Sunday "18:00"))
# 7. today_race_returns_mon: Mon 18:00
Add-KeibaTask "today_race_returns_mon" "TodayRace\today_race_rerturns.bat" (W Monday "18:00")
# 8. update_daily_html: Sat 20:00 + Sun 20:00
Add-KeibaTask "update_daily_html" "MakeHTML\update_daily_html.bat" @((W Saturday "20:00"), (W Sunday "20:00"))
# 9. update_daily_html_mon: Mon 20:00
Add-KeibaTask "update_daily_html_mon" "MakeHTML\update_daily_html.bat" (W Monday "20:00")
# 10. post_weekend_preview: Fri 12:00
Add-KeibaTask "post_weekend_preview" "TodayRace\post_weekend_preview.bat" (W Friday "12:00")
# 11. post_weekend_summary: Tue 20:00
Add-KeibaTask "post_weekend_summary" "TodayRace\post_weekend_summary.bat" (W Tuesday "20:00")
# 12. update_today_content: every day 00:05
Add-KeibaTask "update_today_content" "MakeHTML\update_today_content.bat" (New-ScheduledTaskTrigger -Daily -At "00:05")
# 13. (generate_weekend_preview is now step 3 of weekly_schedule: the preview needs
#     the weekend entries that weekly_schedule fetches, so it must run after it)
# 14. generate_weekly_review: Tue 21:00
Add-KeibaTask "generate_weekly_review" "TodayRace\generate_weekly_review.bat" (W Tuesday "21:00")
# 15. generate_daily_preview: Fri/Sat/Sun/Mon 20:00 (also refreshes next-day odds;
#     skips by itself when the next day has no races)
Add-KeibaTask "generate_daily_preview" "TodayRace\generate_daily_preview.bat" @((W Friday "20:00"), (W Saturday "20:00"), (W Sunday "20:00"), (W Monday "20:00"))
# 16-17. daily trend analysis: Sat / Sun / Mon 20:00 (skips by itself on non-race days)
Add-KeibaTask "daily_trend" "MakeHTML\generate_daily_trend.bat" @((W Saturday "20:00"), (W Sunday "20:00"))
Add-KeibaTask "daily_trend_mon" "MakeHTML\generate_daily_trend.bat" (W Monday "20:00")

# 18-21. One-time race days that are not Sat/Sun/Mon (e.g. Tuesday 2027-01-05 in the
#     New Year schedule). Add the date here and run setup again. Past dates are ignored.
#     (Not weekly, so that normal Tuesdays do not get 4 extra "no race" mails.)
$ExtraRaceDays = @("2027-01-05")
$futureDays = @($ExtraRaceDays | ForEach-Object { [datetime]$_ } | Where-Object { $_ -ge (Get-Date).Date })
function Once([string]$at) {
    @($futureDays | ForEach-Object { New-ScheduledTaskTrigger -Once -At ([datetime]("{0:yyyy-MM-dd} {1}" -f $_, $at)) })
}
if ($futureDays.Count -gt 0) {
    Add-KeibaTask "post_today_race_extra" "TodayRace\post_today_race.bat" (Once "09:00") -Hours 14
    Add-KeibaTask "today_race_returns_extra" "TodayRace\today_race_rerturns.bat" (Once "18:00")
    Add-KeibaTask "update_daily_html_extra" "MakeHTML\update_daily_html.bat" (Once "20:00")
    Add-KeibaTask "daily_trend_extra" "MakeHTML\generate_daily_trend.bat" (Once "20:00")
}

# --- Summary ---
Write-Output ""
$registered = @(Get-ScheduledTask -TaskPath "\keiba\" -ErrorAction SilentlyContinue | Select-Object -ExpandProperty TaskName)
$missing = @($expected | Where-Object { $_ -notin $registered })
Get-ScheduledTask -TaskPath "\keiba\" -ErrorAction SilentlyContinue |
    ForEach-Object {
        $info = $_ | Get-ScheduledTaskInfo
        [pscustomobject]@{ TaskName = $_.TaskName; State = $_.State; NextRun = $info.NextRunTime }
    } | Sort-Object NextRun | Format-Table -AutoSize | Out-String | Write-Output

if ($missing.Count -eq 0 -and $failed.Count -eq 0) {
    Write-Output ("SUCCESS: all {0} tasks registered under \keiba\." -f $expected.Count)
    Wait-AndExit 0
} else {
    Write-Output ("ERROR: {0} task(s) not registered: {1}" -f $missing.Count, ($missing -join ", "))
    Wait-AndExit 1
}
