using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Markup;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using Forms=System.Windows.Forms;
using Obj=System.Collections.Generic.Dictionary<string,object>;
using Settings=System.Collections.Generic.Dictionary<string,string>;

partial class Manager {
    static readonly string home=AppDomain.CurrentDomain.BaseDirectory;
    static readonly string data=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"strata-hybrid");
    static readonly string location=Path.Combine(data,"backend.txt");
    static Stream Resource(string key){return Assembly.GetExecutingAssembly().GetManifestResourceStream(key);}
    static string Json(object v){return new JavaScriptSerializer().Serialize(v);}
    static T Read<T>(string path){return new JavaScriptSerializer().Deserialize<T>(File.ReadAllText(path));}
    static void Write(string path,string s){
        File.WriteAllText(path+".tmp",s,new UTF8Encoding(false));
        if(File.Exists(path))File.Replace(path+".tmp",path,null);else File.Move(path+".tmp",path);
    }
    static void Report(Exception e){File.AppendAllText(Path.Combine(data,"manager.log"),DateTime.Now+" "+e+"\r\n");}
    [STAThread] static void Main(string[] args){
        Directory.CreateDirectory(data);
        Thread.CurrentThread.CurrentCulture=CultureInfo.InvariantCulture;
        bool first;
        using(var signal=new EventWaitHandle(false,EventResetMode.AutoReset,"Local\\strata-hybrid-show",out first)){
            if(!first){signal.Set();return;}
            try{
                var app=new Application();var m=new Manager();
                app.DispatcherUnhandledException+=(s,e)=>{Report(e.Exception);m.Message(e.Exception.Message);e.Handled=true;};
                var wait=ThreadPool.RegisterWaitForSingleObject(signal,(state,late)=>app.Dispatcher.BeginInvoke(new Action(m.Show)),null,-1,false);
                app.Exit+=(s,e)=>{wait.Unregister(null);m.Stop();m.tray.Dispose();};
                app.Run(m.w);
            }catch(Exception ex){Report(ex);MessageBox.Show(I18n.Translate(ex.Message),"strata-hybrid");}
        }
    }
    readonly Window w=LoadWindow();
    readonly Forms.NotifyIcon tray=new Forms.NotifyIcon();
    readonly Dictionary<string,Control> inputs=new Dictionary<string,Control>();
    readonly Settings defaults=new Settings();
    readonly DispatcherTimer timer=new DispatcherTimer {Interval=TimeSpan.FromSeconds(1)};
    string root="",endpoint="",console="";
    int page,seconds;
    bool quitting,engineLog,checking,connected,polling,ready;
    Process server;
    IntPtr job;
    T Get<T>(string n) where T:class{return (T)w.FindName(n);}
    Button Btn(string n){return Get<Button>(n);}
    TextBlock Text(string n){return Get<TextBlock>(n);}
    TextBox Box(string n){return Get<TextBox>(n);}
    void Message(string s){Text("Message").Text=s;}
    void Bind(string n,Action f){Btn(n).Click+=(s,e)=>Guard(f);}
    void Guard(Action f){try{f();}catch(Exception e){Message(e.Message);}}
    void Show(){w.Show();w.WindowState=WindowState.Normal;w.Activate();}
    void Quit(){quitting=true;w.Close();}
    void SelectPage(int ix){
        page=ix;
        var pages=Get<Grid>("Pages");var tabs=Get<StackPanel>("Tabs");
        bool monitor=ix==1;
        Get<Border>("ServiceSidebar").Visibility=monitor?Visibility.Collapsed:Visibility.Visible;
        pages.Margin=monitor?new Thickness(24,0,24,12):new Thickness(24,0,0,12);
        for(int i=0;i<pages.Children.Count;i++){
            pages.Children[i].Visibility=i==ix?Visibility.Visible:Visibility.Collapsed;
            var b=(Button)tabs.Children[i];b.Background=i==ix?(Brush)w.Resources["194642"]:Brushes.Transparent;
            b.Foreground=(Brush)w.Resources[i==ix?"68EBC5":"B0C8D8"];
        }
        RefreshLog();
        if(ix==3&&w.FindName("SetupState")!=null)RefreshSetupState();
    }
    [DllImport("dwmapi.dll")]static extern int DwmSetWindowAttribute(IntPtr hwnd,int attribute,ref int value,int size);
    void DarkFrame(){
        var hwnd=new System.Windows.Interop.WindowInteropHelper(w).Handle;
        int dark=1,edge=0x3C3123,caption=0x231A10,ink=0xF5EEE4;
        if(light){dark=0;edge=0xDCCDC1;caption=0xFFFFFF;ink=0x372619;}
        if(DwmSetWindowAttribute(hwnd,20,ref dark,4)!=0)DwmSetWindowAttribute(hwnd,19,ref dark,4);
        DwmSetWindowAttribute(hwnd,34,ref edge,4);
        DwmSetWindowAttribute(hwnd,35,ref caption,4);
        DwmSetWindowAttribute(hwnd,36,ref ink,4);
    }
    Manager(bool discoverBackend=true){
        w.SourceInitialized+=(s,e)=>DarkFrame();
        var ico=new IconBitmapDecoder(Resource("icon"),BitmapCreateOptions.None,BitmapCacheOption.OnLoad);
        w.Icon=Get<Image>("Logo").Source=ico.Frames.Last();
        w.MaxHeight=SystemParameters.WorkArea.Height;
        w.Width=Math.Min(w.Width,SystemParameters.WorkArea.Width);
        w.Closing+=(s,e)=>{if(!quitting){e.Cancel=true;w.Hide();}};
        tray.Icon=new System.Drawing.Icon(Resource("icon"),32,32);tray.Text="strata-hybrid";
        var menu=new Forms.ContextMenuStrip();
        menu.Items.Add("显示管理器",null,(s,e)=>Show());
        menu.Items.Add("启动服务",null,(s,e)=>{Show();Guard(()=>Launch(false));});
        menu.Items.Add("停止服务",null,(s,e)=>Stop());
        menu.Items.Add("退出",null,(s,e)=>Quit());tray.ContextMenuStrip=menu;
        tray.DoubleClick+=(s,e)=>Show();tray.Visible=true;
        var tabs=Get<StackPanel>("Tabs");
        foreach(Button tab in tabs.Children)tab.Click+=(s,e)=>SelectPage(tabs.Children.IndexOf((Button)s));
        group="EngineOptions";Field("BackendKind","推理后端","strata","strata","llama.cpp");Field("RdnaPreset","RDNA2 预设","auto","auto","fast","strict");group=null;
        Field("Context","上下文 · tokens","262144");Field("Resident","常驻 KV · tokens","32768");
        Field("KV","KV 格式","nvfp4","nvfp4","q4_0","k8v4","fp16","fp8");Field("Reserve","显存预留 · MiB","1536");
        group="QwenDraftOptions";
        Field("MtpOn","Qwen4 投机解码","开启","开启","关闭","DFlash2");
        Field("Spec","MTP 窗口","3","0","1","2","3","4","5","6","7","8");Field("Threshold","MTP 置信度","0.5");
        Field("QwenDraftWindow","DFlash2 窗口","6","2","3","4","5","6","7","8");Field("QwenDraftConf","DFlash2 置信度","0.35");
        group=null;
        AddPath("QwenDraftPack","DFlash2 .pack","QwenPackPaths");
        Bind("ConvertQwenDraft",ConvertQwenDraft);
        Field("Effort","默认思考档位","high","none","low","medium","high","xhigh");Field("Budget","思考预算","0");
        Field("Vision","视觉","开启","开启","关闭","HIP");Field("Threads","视觉线程","6");Field("Port","服务端口","8179");
        Field("temperature","温度","1");Field("top_p","Top P","0.95");Field("top_k","Top K","20");Field("seed","随机种子","");
        AdvancedControls();
        MonitorControls();
        Bind("Exit",Quit);Bind("Stop",Stop);Bind("Start",()=>Launch(false));Bind("Check",()=>Launch(true));
        Bind("Save",()=>Save(true));Bind("Reset",()=>{Apply(defaults);Message("已恢复参数，点击保存后生效。");});
        Bind("Open",()=>Process.Start("explorer.exe","\""+root+"\""));
        Bind("Copy",()=>{Clipboard.SetText(Text("Url").Text);Message("已复制 API 地址。");});
        Bind("BackendPick",()=>Pick(true));Bind("ModelPick",()=>Pick(false));
        Bind("SwitchLog",()=>{engineLog=!engineLog;Btn("SwitchLog").Content=engineLog?"查看启动日志":"查看引擎日志";RefreshLog();});
        Bind("CopyLog",()=>{Clipboard.SetText(Box("Logs").Text);Message("日志已复制。");});
        foreach(string id in new[]{"Host","Port"})((TextBox)inputs[id]).TextChanged+=(s,e)=>Text("Url").Text=Endpoint()+"/v1";
        Apply(defaults);SelectPage(0);
        var found=discoverBackend?(Find(home)??(File.Exists(location)?Find(File.ReadAllText(location)):null)):null;
        if(found!=null)Guard(()=>Load(found));else Message("请选择带有 launch.py 和 bin 文件夹的 Kickskii 后端目录。");
        State();timer.Tick+=(s,e)=>Tick();timer.Start();
        InitLanguage();
        ((ComboBox)inputs["BackendKind"]).SelectionChanged+=(s,e)=>{if(Value("BackendKind")==null)return;UpdateBackendUi();UpdateModel();State();if(page==3)RefreshSetupState();};
        ((ComboBox)inputs["RdnaPreset"]).SelectionChanged+=(s,e)=>{UpdatePreset();UpdateBackendUi();};
        foreach(string key in new[]{"MtpOn","Spec"})((ComboBox)inputs[key]).SelectionChanged+=(s,e)=>UpdateDraftUi();
        UpdateBackendUi();
    }
    void Field(string id,string title,string value,params string[] choices){
        var stack=new StackPanel{Margin=new Thickness(0,0,9,13)};
        stack.Children.Add(new TextBlock{Text=title,Style=(Style)w.Resources["hint"],Margin=new Thickness(0,0,0,6)});
        Control c;
        if(choices.Length>0)c=new ComboBox{ItemsSource=choices,Padding=new Thickness(8,4,4,4),VerticalContentAlignment=VerticalAlignment.Center};
        else c=new TextBox();
        c.Name=id;c.Height=36;stack.Children.Add(c);inputs[id]=c;defaults[id]=value;
        Get<Panel>(group??(char.IsLower(id[0])?"Sampling":"Options")).Children.Add(stack);
    }
    string Value(string id){var c=inputs[id];return c is ComboBox?(string)((ComboBox)c).SelectedItem:((TextBox)c).Text.Trim();}
    void Apply(Settings cfg){
        foreach(var kv in inputs){string v=cfg.ContainsKey(kv.Key)?cfg[kv.Key]:defaults[kv.Key];
            if(kv.Value is ComboBox){var b=(ComboBox)kv.Value;b.SelectedItem=b.Items.Contains(v)?v:defaults[kv.Key];}else ((TextBox)kv.Value).Text=v;}
        UpdateModel();UpdatePreset();UpdateBackendUi();
    }
    string Find(string path){
        foreach(var p in new[]{path,Path.Combine(path,"backend")})
            if(File.Exists(Path.Combine(p,"launch.py"))&&File.Exists(Path.Combine(p,"bin","strata.exe"))&&File.Exists(Path.Combine(p,"runtime","python.exe")))return Path.GetFullPath(p);
        return null;
    }
    string FileAt(string file){return Path.Combine(root,file);}
    void Pick(bool backend){
        using(var dlg=new Forms.FolderBrowserDialog{ShowNewFolderButton=false,Description=I18n.Translate(backend?"选择 Kickskii 后端目录":"选择含当前后端所需 GGUF 分片的目录"),SelectedPath=backend?root:Box("Model").Text}){
            if(dlg.ShowDialog()!=Forms.DialogResult.OK)return;
            if(!backend){Box("Model").Text=dlg.SelectedPath;return;}
            var p=Find(dlg.SelectedPath);if(p==null)throw new Exception("目录不完整，请选择含 launch.py、bin 和 runtime 的后端目录。");
            Load(p);Write(location,p);State();
        }
    }
    string modelName="—",quant="—",qwenName="Qwen4-35B-A3B";
    void Identify(string p){
        string kickName=V(Read<Obj>(Path.Combine(p,"Kickskii.json")),"model_name");
        qwenName=string.IsNullOrEmpty(kickName)?"Qwen4-35B-A3B":kickName;
        modelName=qwenName;
        string file=null;
        string manifest=Path.Combine(p,"model.json");
        if(File.Exists(manifest)){
            var files=Read<Obj>(manifest);
            file=files.Keys.FirstOrDefault(k=>k.IndexOf("00001-of",StringComparison.OrdinalIgnoreCase)>=0 && !k.StartsWith("mmproj",StringComparison.OrdinalIgnoreCase))
                ??files.Keys.FirstOrDefault(k=>k.EndsWith(".gguf",StringComparison.OrdinalIgnoreCase)&&!k.StartsWith("mmproj",StringComparison.OrdinalIgnoreCase));
        }
        if(file==null){
            quant=I18n.Translate("待准备");
            Text("ModelTitle").Text=modelName+"   /   "+quant;Text("ModelTitle").ToolTip="";
            Text("Quant").Text=quant;Text("Quant").ToolTip="";
            Text("ModelFile").Text=I18n.Translate("尚未准备模型：请在「启动配置」选择模型目录，再到「工具」页点击「一键配置」。");
            return;
        }
        string stem=System.Text.RegularExpressions.Regex.Replace(Path.GetFileNameWithoutExtension(file),@"(?i)-\d+-of-\d+$","");
        quant=stem.StartsWith(modelName+"-",StringComparison.OrdinalIgnoreCase)?stem.Substring(modelName.Length+1):stem;
        Text("ModelTitle").Text=modelName+"   /   "+quant;
        Text("ModelTitle").ToolTip=file;
        Text("ModelFile").Text=I18n.Translate("主分片   ")+file;
        Text("Quant").Text=quant;
        Text("Quant").ToolTip=file;
    }
    void Load(string p){
        Identify(p);
        root=p;Box("Backend").Text=p;Box("Backend").ToolTip=p;
        rocCacheAt=DateTime.MinValue;
        Write(location,root);
        var cfg=File.Exists(FileAt("manager.json"))?Read<Settings>(FileAt("manager.json")):new Settings();
        bool hasGlimmer=HasGlimmer(p);
        SetBackendChoices(hasGlimmer);
        Apply(cfg);Box("Model").Text=cfg.ContainsKey("Model")?cfg["Model"]:Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),@".lmstudio\models\ISTA-DASLab\Qwen4-35B-A3B-GSQ-RCO-GGUF");
        bundledModel=Box("Model").Text;
        console=Tail(FileAt("manager.log"));
        if(!hasGlimmer&&cfg.ContainsKey("BackendKind")&&cfg["BackendKind"]=="strata-glimmer")Message(MissingGlimmer);
        else Message(IsQwen?"已识别 Kickskii 后端。请确认模型目录后到「工具」页点击「一键配置」。":"选择原始 GGUF，直接检查并启动，无需标定或转换。");
        if(page==3)RefreshSetupState();
    }
    double Number(string k,double low,double high,bool whole){
        double x;if(!double.TryParse(Value(k),NumberStyles.AllowDecimalPoint,CultureInfo.InvariantCulture,out x)||double.IsNaN(x)||x<low||x>high||(whole&&x!=Math.Truncate(x)))throw new Exception(k+" 应在 "+low+" 到 "+high+" 之间"+(whole?"且为整数":""));return x;
    }
    void Save(bool notify){
        if(root=="")throw new Exception("请先选择后端目录。");
        var cfg=inputs.Keys.ToDictionary(k=>k,k=>Value(k));
        cfg["Model"]=Box("Model").Text.Trim().Trim('"');
        if(IsQwen&&Value("Native")==""&&!Directory.Exists(cfg["Model"]))throw new Exception("模型目录不存在，请重新选择。");
        ValidateAdvanced();
        double max=Number(IsLlama?"LlamaContext":IsGlimmer?"GlimmerContext":"Context",IsLlama?512:IsGlimmer?4096:1024,524288,true);
        if(IsQwen){Number("Resident",0,max,true);Number("Threads",1,128,true);}
        if(!IsGlimmer)Number("Reserve",0,16384,true);
        Number("Port",1,65535,true);Number("Budget",0,max,true);
        var shared=new Obj{{"temperature",Number("temperature",0,2,false)},{"top_p",Number("top_p",0.001,1,false)},{"top_k",(int)Number("top_k",1,64,true)}};
        if(Value("seed")!="")shared["seed"]=(int)Number("seed",1,int.MaxValue,true);
        if(server!=null){if(!connected)throw new Exception("请等待服务就绪。");if(IsLlama)throw new Exception("llama.cpp 采样默认值需停止服务后保存；API 请求可自行覆盖。");Http(endpoint+"/settings",Json(new {defaults=shared}));}
        else if(!IsLlama)Write(FileAt(IsGlimmer?"run.glimmer.shared-settings.json":"run.shared-settings.json"),Json(shared));
        Write(FileAt("manager.json"),Json(cfg));Write(location,root);
        if(notify)Message(server==null?"配置已保存。":"采样参数已应用至后续请求。");
    }

    [DllImport("kernel32.dll",SetLastError=true)]static extern IntPtr CreateJobObject(IntPtr attr,string name);
    [DllImport("kernel32.dll",SetLastError=true)]static extern bool AssignProcessToJobObject(IntPtr job,IntPtr process);
    [DllImport("kernel32.dll")]static extern bool TerminateJobObject(IntPtr job,uint status);
    [DllImport("kernel32.dll")]static extern bool CloseHandle(IntPtr h);
    [DllImport("kernel32.dll")]static extern bool SetInformationJobObject(IntPtr job,int kind,byte[] info,int length);
    [DllImport("kernel32.dll")]static extern bool QueryInformationJobObject(IntPtr job,int kind,byte[] info,int length,IntPtr returned);
    void Launch(bool check){
        if(server!=null||utility!=null)return;
        ready=false;clearMarker="";
        UpdateModel();
        Save(false);checking=check;connected=false;seconds=0;console="";engineLog=false;Btn("SwitchLog").Content="查看引擎日志";
        endpoint=Endpoint();
        var info=new ProcessStartInfo(Python(),"-I -X utf8 -u launch.py"+(check?" --check":"")){
            WorkingDirectory=root,CreateNoWindow=true,UseShellExecute=false,RedirectStandardError=true,RedirectStandardOutput=true,StandardOutputEncoding=Encoding.UTF8,StandardErrorEncoding=Encoding.UTF8};
        info.EnvironmentVariables["STRATA_HYBRID_LANGUAGE"]=I18n.Language;
        var proc=new Process{StartInfo=info};
        DataReceivedEventHandler log=(s,e)=>{if(e.Data!=null)w.Dispatcher.BeginInvoke(new Action(()=>{if(server==proc)Append(e.Data);}));};
        proc.OutputDataReceived+=log;proc.ErrorDataReceived+=log;
        job=CreateJobObject(IntPtr.Zero,null);
        try{
            var limits=new byte[144];limits[17]=32;
            if(job==IntPtr.Zero||!SetInformationJobObject(job,9,limits,limits.Length))throw new Exception("创建 Windows 作业失败。");
            proc.Start();if(!AssignProcessToJobObject(job,proc.Handle)){proc.Kill();throw new Exception("无法管理后端进程。");}
            server=proc;proc.BeginOutputReadLine();proc.BeginErrorReadLine();
        }catch{Stop();throw;}
        ClearMonitor();
        State();Message(check?"正在校验文件及端口…":"正在加载模型，详细进度见后台日志。");
    }
    void Append(string s){
        if(s.Contains("ready: http"))ready=true;
        console+=s+"\r\n";if(console.Length>64000)console=console.Substring(console.Length-56000);
        try{File.AppendAllText(FileAt("manager.log"),s+"\r\n");}catch(IOException){}
        if(server!=null&&!checking&&!connected&&!s.StartsWith("--")&&s.Contains("experts"))Text("Phase").Text="正在加载专家权重…";
    }
    void Stop(){
        if(job!=IntPtr.Zero){
            TerminateJobObject(job,0);
            var accounting=new byte[48];var deadline=DateTime.UtcNow.AddSeconds(10);
            while(DateTime.UtcNow<deadline&&QueryInformationJobObject(job,1,accounting,accounting.Length,IntPtr.Zero)&&BitConverter.ToUInt32(accounting,40)!=0)Thread.Sleep(50);
            CloseHandle(job);job=IntPtr.Zero;
        }
        if(server!=null){server.WaitForExit(2500);server.Dispose();server=null;}
        connected=false;checking=false;State();Message("服务已停止。");
        if(w.FindName("MonitorState")!=null)Text("MonitorState").Text="服务已停止；保留上次采样，非实时数据。";
    }
    void State(){
        bool off=server==null;
        Text("Status").Text=off?"●  已停止":checking?"●  检查中":connected?"●  就绪":"●  加载中";
        Get<StackPanel>("Locked").IsEnabled=Btn("Reset").IsEnabled=off&&utility==null;
        Get<StackPanel>("AdvancedPanel").IsEnabled=off;
        Btn("Chat").IsEnabled=connected;Btn("Bench").IsEnabled=connected&&IsQwen;
        if(w.FindName("Setup")!=null){Btn("Setup").IsEnabled=off&&root!=""&&utility==null;Btn("Recheck").IsEnabled=off&&root!=""&&utility==null;}
        Btn("Check").IsEnabled=Btn("Start").IsEnabled=off&&root!=""&&utility==null;Btn("Stop").IsEnabled=!off;
        Btn("BackendPick").IsEnabled=off&&utility==null;
        foreach(string key in new[]{"Device","Large","Venv","Prepare","Parity","Unpack","Original","Import"})Btn(key).IsEnabled=off&&root!=""&&utility==null;
        if(!IsQwen)foreach(string key in new[]{"Device","Large","Prepare","Parity","Unpack","Original","Detect","Bundled"})Btn(key).IsEnabled=false;
        else foreach(string key in new[]{"Detect","Bundled"})Btn(key).IsEnabled=off&&utility==null;
        Btn("Open").IsEnabled=root!="";Btn("Save").IsEnabled=root!=""&&(off||connected);
        Btn("LoraInspect").IsEnabled=off&&utility==null&&root!="";
        Btn("ConvertQwenDraft").IsEnabled=off&&utility==null&&root!=""&&IsQwen;
        Get<ProgressBar>("Progress").IsIndeterminate=!off&&!connected;
        Get<ProgressBar>("Progress").Value=connected?100:0;
        Text("Phase").Text=off?"等待启动":connected?"已就绪":checking?"正在检查…":"加载模型中…";
        if(off){Text("Rate").Text="—";Text("Summary").Text=(IsQwen?"引擎     Kickskii RDNA2":BackendTitle+" · HIP 7.2")+"\n模型     "+modelName;}
    }
    static string Tail(string p){
        if(!File.Exists(p))return "";
        using(var f=new FileStream(p,FileMode.Open,FileAccess.Read,FileShare.ReadWrite|FileShare.Delete)){
            f.Position=Math.Max(0,f.Length-64000);using(var r=new StreamReader(f))return r.ReadToEnd();}
    }
    void RefreshLog(){
        if(page!=2)return;
        string text=engineLog&&root!=""&&!IsLlama?Tail(FileAt(IsGlimmer?"Glimmer.log":"Kickskii.log")):console;
        if(engineLog&&clearMarker.Length>0){int pos=text.LastIndexOf(clearMarker,StringComparison.Ordinal);if(pos>=0)text=text.Substring(pos+clearMarker.Length);}
        if(Box("Logs").Text!=text){Box("Logs").Text=text;Box("Logs").ScrollToEnd();}
    }
    static Obj Http(string url,string payload=null){
        var req=(HttpWebRequest)WebRequest.Create(url);req.Proxy=null;req.Timeout=1800;req.ReadWriteTimeout=1800;
        if(payload!=null){req.Method="POST";req.ContentType="application/json";var bytes=Encoding.UTF8.GetBytes(payload);req.ContentLength=bytes.Length;using(var stream=req.GetRequestStream())stream.Write(bytes,0,bytes.Length);}
        using(var response=req.GetResponse())using(var reader=new StreamReader(response.GetResponseStream()))return new JavaScriptSerializer{MaxJsonLength=16000000}.Deserialize<Obj>(reader.ReadToEnd());
    }
    async void Tick(){
        if(followSystem){bool current=WindowsLight();if(current!=light)SetTheme(current);}
        RefreshLog();if(server==null)return;
        if(server.HasExited){bool ok=checking&&server.ExitCode==0;Stop();if(!ok)SelectPage(2);Message(ok?"配置检查通过，未加载 GPU。":"后端已退出，请查看后台日志。");return;}
        if(checking||polling)return;
        var proc=server;var url=endpoint;bool llama=IsLlama;polling=true;seconds++;
        try{
            if(!connected&&!ready){if(seconds>180)Message("加载时间较长，建议检查后台日志。");return;}
            var m=await Task.Run(()=>llama?LlamaMetrics(url):Http(url+"/metrics"));if(server!=proc)return;
            if(!connected){
                if(llama){
                    var index=await Task.Run(()=>Http(url+"/v1/models"));if(server!=proc)return;
                    llamaAlias=ApiModelName(index);
                }
                connected=true;State();Message(IsLlama?"llama.cpp ready · API model: "+llamaAlias:IsGlimmer?"strata-glimmer ready · API model: muse-glimmer":"服务已就绪。"+(Value("Port")=="8179"?"可在 OpenCode 选择 strata-hybrid/qwen4-35b-a3b。":"请同步更新客户端端口。"));if(Value("Browser")=="开启")OpenChat();
            }
            if(IsLlama)RenderLlama(m);else if(IsGlimmer)RenderGlimmer(m);else Render(m);
        }catch(Exception e){if(server==proc){Message("监控读取失败，正在重试。"+e.Message);Text("MonitorState").Text="监控连接中断；当前显示上次采样，非实时数据。";}}finally{polling=false;}
    }
    static string V(Obj o,string key){return o.ContainsKey(key)&&o[key]!=null?o[key].ToString():"—";}
    static double D(Obj o,string key){double x;return double.TryParse(V(o,key),out x)?x:0;}
    static string Mem(Obj o,string key){return D(o,key)>0?(D(o,key)/1073741824).ToString("0.0")+" GiB":"—";}
    PerformanceCounter[] memoryCounters;
    double VideoMemory(){
        try{
            const string group="GPU Adapter Memory";
            if(memoryCounters==null)memoryCounters=new PerformanceCounterCategory(group).GetInstanceNames().Select(n=>new PerformanceCounter(group,"Dedicated Usage",n)).ToArray();
            return memoryCounters.Max(c=>(double)c.RawValue);
        }catch{return 0;}
    }
}
