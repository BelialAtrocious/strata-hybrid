param([string]$Action)
[Console]::OutputEncoding=[Text.Encoding]::UTF8
Add-Type -AssemblyName UIAutomationClient,UIAutomationTypes,WindowsBase
$proc=Get-Process -Name strata-hybrid
$window=[System.Windows.Automation.AutomationElement]::FromHandle($proc.MainWindowHandle)
function FindControl([string]$name){
    $condition=[System.Windows.Automation.PropertyCondition]::new([System.Windows.Automation.AutomationElement]::AutomationIdProperty,$name)
    $window.FindFirst([System.Windows.Automation.TreeScope]::Descendants,$condition)
}
if($Action -eq 'status'){
    foreach($key in 'Message','Status','Phase','Rate','Summary','Live'){(FindControl $key).Current.Name}
}elseif($Action -like 'kv=*'){
    $box=FindControl KV
    $dropdown=$box.GetCurrentPattern([System.Windows.Automation.ExpandCollapsePattern]::Pattern)
    $dropdown.Expand()
    $items=$box.FindAll([System.Windows.Automation.TreeScope]::Descendants,[System.Windows.Automation.Condition]::TrueCondition)
    foreach($item in $items){
        if($item.Current.ControlType -ne [System.Windows.Automation.ControlType]::ListItem){continue}
        $item.Current.Name
        if($item.Current.Name -eq $Action.Substring(3)){$item.GetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern).Select()}
    }
    $dropdown.Collapse()
}elseif($Action -eq 'capture'){
    Add-Type -AssemblyName System.Drawing
    Add-Type 'using System; using System.Runtime.InteropServices; public class Capture { [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr h,IntPtr dc,uint flags); }'
    $r=$window.Current.BoundingRectangle
    $bmp=[Drawing.Bitmap]::new([int]$r.Width,[int]$r.Height)
    $g=[Drawing.Graphics]::FromImage($bmp)
    $dc=$g.GetHdc()
    [Capture]::PrintWindow($proc.MainWindowHandle,$dc,2)
    $g.ReleaseHdc($dc)
    $g.Dispose()
    $bmp.Save("$env:TEMP\opencode\hybrid.png",[Drawing.Imaging.ImageFormat]::Png)
    $bmp.Dispose()
}elseif($Action -eq 'hide'){
    $proc.CloseMainWindow()
}elseif($Action -eq 'monitor'){
    $condition=[System.Windows.Automation.PropertyCondition]::new([System.Windows.Automation.AutomationElement]::NameProperty,([string][char]0x76d1+[char]0x63a7))
    $tab=$window.FindFirst([System.Windows.Automation.TreeScope]::Descendants,$condition)
    $tab.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
}else{
    (FindControl $Action).GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
}
