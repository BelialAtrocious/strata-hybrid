using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net;
using System.Text.RegularExpressions;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Markup;
using Forms=System.Windows.Forms;
using Settings=System.Collections.Generic.Dictionary<string,string>;
using Obj=System.Collections.Generic.Dictionary<string,object>;

partial class Manager {
    static readonly string themeFile=Path.Combine(data,"theme.txt");
    static readonly string[] night="062920 090F15 0B141D 0E171F 101A23 14212C 18232F 194642 1B2A36 215473 23313C 265069 28394B 283B4B 296872 2D3B45 304254 365063 36DFAD 405465 42E4BB 43C9AC 44DFB1 50E6BA 528398 57E5BD 68EBC5 69D7F5 8CE2CA 95ACBF ACC5D6 AED1E2 B0C8D8 CEE0EB E4EEF5 E5F1FA".Split(' ');
    static readonly string[] day="FFFFFF EFF4F8 F3F8FB E9F0F4 FFFFFF FFFFFF F4F8FB D5F2EA E5EEF4 215473 D3E0E8 CFE5F3 C8D8E2 E2ECF4 296872 D5E1E9 BFD0DB A2BDCC 007D64 9EB3C3 09856D 008571 008668 00795F 608CAB 00775E 006855 09678B 00765E 50687B 526E82 30586F 3B586E 254358 172F42 1B354A".Split(' ');
    static Window LoadWindow(){
        using(var r=new StreamReader(Resource("view"))){
            var xaml=Regex.Replace(r.ReadToEnd(),"#([0-9A-F]{6})","{DynamicResource $1}");
            return (Window)XamlReader.Parse(xaml);
        }
    }
    bool light;
    bool followSystem;
    static bool WindowsLight(){
        try{
            return !Equals(Microsoft.Win32.Registry.GetValue(@"HKEY_CURRENT_USER\Software\Microsoft\Windows\CurrentVersion\Themes\Personalize","AppsUseLightTheme",1),0);
        }catch(System.Security.SecurityException){return true;}
        catch(UnauthorizedAccessException){return true;}
    }
    void InitTheme(){
        var picker=Get<ComboBox>("Theme");
        var modes=new[]{"system","light","dark"};
        picker.ItemsSource=new[]{"跟随系统","浅色","深色"};
        string saved=File.Exists(themeFile)?File.ReadAllText(themeFile).Trim():"system";
        picker.SelectedIndex=Math.Max(0,Array.IndexOf(modes,saved));
        followSystem=picker.SelectedIndex==0;
        SetTheme(followSystem?WindowsLight():picker.SelectedIndex==1);
        picker.SelectionChanged+=(s,e)=>Guard(()=>{
            followSystem=picker.SelectedIndex==0;
            SetTheme(followSystem?WindowsLight():picker.SelectedIndex==1);
            Write(themeFile,modes[picker.SelectedIndex]);
        });
    }
    void SetTheme(bool useLight){
        light=useLight;
        for(int i=0;i<night.Length;i++)w.Resources[night[i]]=new SolidColorBrush((Color)ColorConverter.ConvertFromString("#"+(light?day[i]:night[i])));
        SelectPage(page);
        if(w.IsLoaded)DarkFrame();
    }
    string group,clearMarker="";
    static readonly string[] flags={"Experimental","Mmq","Dense","Proven","Expdec","Down","Proxy","StreamOff"};
    readonly string[] paths={"Pack","Native","Ple","Profile","MtpDir","Tokenizer","Projector","Reader","PythonExe"};
    string Endpoint(){string host=Value("Host");return "http://"+(host=="0.0.0.0"?"127.0.0.1":host)+":"+Value("Port");}
    string Python(){return Value("PythonExe")==""?FileAt("runtime/python.exe"):Value("PythonExe");}
    void OpenChat(){Process.Start(endpoint+"/");}
    void SetValue(string key,string value){var c=inputs[key];if(c is ComboBox)((ComboBox)c).SelectedItem=value;else ((TextBox)c).Text=value;}
    void Toggle(string key,string title,string initial="关闭"){Field(key,title,initial,"开启","关闭");}
    void AdvancedControls(){
        DirectEngineControls();
        group="LoraOptions";Toggle("LoraOn","启用 LoRA");Field("LoraScale","LoRA 强度","1");
        group=null;
        inputs["LoraPath"]=Box("LoraPath");defaults["LoraPath"]="";
        Bind("LoraFile",()=>{var d=new Microsoft.Win32.OpenFileDialog{Filter=I18n.Translate("LoRA 适配器|*.gguf;*.safetensors")};if(d.ShowDialog(w)==true)Box("LoraPath").Text=d.FileName;});
        Bind("LoraFolder",()=>{var dir=Folder();if(dir!=null)Box("LoraPath").Text=dir;});
        Bind("LoraInspect",()=>{
            if(root=="")throw new Exception("请先选择后端目录。");
            string temp=Path.GetTempFileName();
            var cfg=inputs.Keys.ToDictionary(k=>k,k=>Value(k));cfg["Model"]=Box("Model").Text;
            Write(temp,Json(cfg));
            Tool(Python(),"-I -X utf8 -u launch.py --lora-inspect \""+temp+"\"",null,code=>File.Delete(temp));
        });
        Bind("LoraCache",()=>{if(root!=""){string dir=FileAt("lora-cache");Directory.CreateDirectory(dir);Process.Start("explorer.exe","\""+dir+"\"");}});
        group="Flags";
        string[] names={"GFX103X 实验内核","PREFILL_MMQ","DENSE_I8 + UPMIX / F32O","ROUTE / HC_Q8 / TSUM","EXPDEC · Gate / Up","EXPDEC_DOWN","MTP · 2-bit 草稿代理","禁用 SH_STREAM"};
        for(int i=0;i<flags.Length;i++)Field(flags[i],names[i],"自动","自动","开启","关闭");
        Toggle("Deterministic","确定性模式");
        group="Kernels";Field("R","EXPDEC R","auto");Field("DR","EXPDEC DR","auto");Field("MinB","EXPDEC MINB","auto");
        group="Memory";Field("Prefill","预填充块 · tokens","auto");Field("Cache","会话缓存 · MiB","0");Field("Slots","会话缓存槽位","4");
        Field("PromptCache","输入检查点数量","6");Field("CacheEvery","检查点间隔 · tokens","4096");
        Toggle("CacheTail","保留输入尾部检查点","开启");Toggle("CacheSpread","分散保留历史检查点","开启");
        Field("Pin","Arena Pin · GiB","auto");Field("Keep","RAM Keep · GiB","auto");Field("PleIo","PLE 读取方式","direct","direct","mmap","ram");
        Toggle("LargePages","大页优化（管理员）","开启");Toggle("PleOn","启用 PLE","开启");Toggle("DenseSame","Native 同时用于 Dense","开启");
        Field("Host","监听地址","127.0.0.1");Toggle("Browser","就绪后打开聊天");Field("ImageTokens","视觉 token 上限","1024");
        group=null;
        string[] labels={"Pack 目录","Native GGUF","PLE 分片","专家 Profile","MTP 目录","Tokenizer","视觉 mmproj","视觉程序","Python 程序"};
        for(int i=0;i<paths.Length;i++)AddPath(paths[i],labels[i]);
        ((TextBox)inputs["Native"]).TextChanged+=(s,e)=>UpdateModel();
        foreach(string key in flags.Concat(new[]{"R","DR","MinB","KV"})){
            if(inputs[key] is ComboBox)((ComboBox)inputs[key]).SelectionChanged+=(s,e)=>UpdatePreset();
            else ((TextBox)inputs[key]).TextChanged+=(s,e)=>UpdatePreset();
        }
        Bind("Advanced",()=>SelectPage(3));Bind("AdvancedSave",()=>Save(true));
        Bind("Fast",()=>Preset(1));Bind("Strict",()=>Preset(2));Bind("Neutral",()=>Preset(0));
        Bind("Bundled",RestoreBundled);
        Bind("Detect",()=>{string dir=Folder();if(dir!=null)Detect(dir);});
        Bind("ClearLog",()=>{if(engineLog&&!IsLlama){var s=Tail(FileAt(IsGlimmer?"Glimmer.log":"Kickskii.log"));clearMarker=s.Substring(Math.Max(0,s.Length-160));}else console="";RefreshLog();});
        Bind("Chat",OpenChat);Bind("Import",ImportConfig);Bind("Export",ExportConfig);
        Bind("Original",()=>Process.Start(FileAt("bin/StrataLauncher.exe")));
        Bind("Device",()=>Tool("bin/strata-device.exe",""));Bind("Parity",()=>Tool("bin/tests/run_tests.bat",""));
        Bind("Unpack",()=>{if(File.Exists(FileAt("bin/amd_comgr.dll.zip")))Tool("bin/unpack_comgr.bat","");else Message("此后端已解包，运行库位于 bin 目录。");});
        Bind("Large",()=>Tool("bin/enable_large_pages.bat","",null,code=>{if(code==0)MarkLargeGranted();privCacheAt=DateTime.MinValue;}));
        Bind("Venv",()=>Tool(FileAt("runtime/python.exe"),"-X utf8 -m venv --without-pip --system-site-packages terminal/.venv",()=>SetValue("PythonExe",FileAt("terminal/.venv/Scripts/python.exe"))));
        Bind("Bench",()=>{Directory.CreateDirectory(FileAt("bin/logs"));Tool(Python(),"-X utf8 -u bin/bench_ab.py --url "+endpoint+" --label strata-hybrid --log Kickskii.log --out bin/logs/bench_"+DateTime.Now.ToString("yyyyMMdd_HHmmss")+".json");});
        Bind("Prepare",Prepare);
        if(Get<TextBlock>("LargeState")!=null)Text("LargeState").Text=LargePageState()+"。修改权限后重新登录生效。";
        InitTheme();
        SetupControls();
    }
    string LargePageState(){
        try{
            var info=new ProcessStartInfo(Path.Combine(Environment.SystemDirectory,"whoami.exe"),"/priv"){UseShellExecute=false,CreateNoWindow=true,RedirectStandardOutput=true};
            using(var p=Process.Start(info)){
                var output=p.StandardOutput.ReadToEnd();p.WaitForExit();
                if(p.ExitCode==0)return output.Contains("SeLockMemoryPrivilege")?"当前登录会话已获大页权限":"当前登录会话未获大页权限";
            }
        }catch(System.ComponentModel.Win32Exception){}
        return "无法读取大页权限";
    }
    void ValidateAdvanced(){
        if(IsGlimmer){double context=Number("GlimmerContext",4096,524288,true),cache=Number("GlimmerSlotCache",0,16384,true);
            if(Value("GlimmerCpuFfn")!="auto")Number("GlimmerCpuFfn",0,78,true);
            if(GlimmerDot2&&Value("GlimmerDrafting")!="off")throw new Exception("使用 dot2 时请将 Glimmer 投机解码设为 off。");
            if(Value("GlimmerPrefill")=="dot2-512"&&(cache!=0||context>131072||Value("GlimmerKV")!="q8_0"||Value("GlimmerSwaKV")!="q8_0"||
                (Value("GlimmerCpuFfn")!="auto"&&Value("GlimmerCpuFfn")!="0")))
                throw new Exception("dot2-512 需要双 q8_0、上下文不超过 131072、CPU FFN auto 或 0、会话缓存 0。");
            if(Value("LoraOn")=="开启")throw new Exception("Hybrid LoRA 仅适用于 Strata，请先关闭。");
            if(Value("Host")!="127.0.0.1"&&Value("Host")!="localhost")throw new Exception("此后端当前仅支持本机监听。");
            if(!File.Exists(Python()))throw new Exception("找不到 Python 程序。");return;}
        if(IsLlama){Number("LlamaContext",512,524288,true);Number("LlamaThreads",1,256,true);if(Value("LlamaGpuLayers")!="auto"&&Value("LlamaGpuLayers")!="all")Number("LlamaGpuLayers",0,1000,true);
            Number("LlamaBatch",1,32768,true);Number("LlamaUbatch",1,Number("LlamaBatch",1,32768,true),true);Number("LlamaParallel",1,64,true);
            if(Value("LlamaVision")!="off")Number("LlamaImageTokens",1,65536,true);
            if(Value("LlamaSpecType")!="none"){double draft=Number("LlamaDraftMax",1,64,true);Number("LlamaDraftMin",0,draft,true);
                Number("LlamaDraftThreads",1,256,true);Number("LlamaDraftPMin",0,1,false);
                if(Value("LlamaDraftGpuLayers")!="auto"&&Value("LlamaDraftGpuLayers")!="all")Number("LlamaDraftGpuLayers",0,1000,true);}
            if(Value("LoraOn")=="开启")throw new Exception("Hybrid LoRA 仅适用于 Strata，请先关闭。");
            if(Value("Host")!="127.0.0.1"&&Value("Host")!="localhost")throw new Exception("llama.cpp 当前仅支持本机监听。");
            if(!File.Exists(Python()))throw new Exception("找不到 Python 程序。");return;}
        IPAddress addr;string host=Value("Host");
        if(host!="localhost"&&(!IPAddress.TryParse(host,out addr)||addr.AddressFamily!=System.Net.Sockets.AddressFamily.InterNetwork))throw new Exception("监听地址应为 IPv4 地址或 localhost。");
        foreach(var key in new[]{"R","DR","MinB","Pin","Keep","Prefill"})if(Value(key)!="auto")Number(key,key=="Prefill"?512:key=="Pin"||key=="Keep"?0:1,key=="Prefill"?16384:key=="MinB"?16:key=="R"||key=="DR"?8:64,true);
        Number("Cache",0,16384,true);Number("Slots",1,128,true);Number("ImageTokens",1,65536,true);
        Number("PromptCache",0,64,true);Number("CacheEvery",0,524288,true);
        if(Value("MtpOn")=="DFlash2"){
            Number("QwenDraftWindow",2,8,true);Number("QwenDraftConf",0,1,false);
            string draft=Value("QwenDraftPack");
            if(!draft.EndsWith(".pack",StringComparison.OrdinalIgnoreCase)||!File.Exists(FileAt(draft)))
                throw new Exception("请选择 Qwen4 DFlash2 的 .pack 文件。");
        }else if(Value("MtpOn")=="开启"&&Value("Spec")!="0")Number("Threshold",0,1,false);
        if(Value("LoraOn")=="开启"){
            double scale;if(!double.TryParse(Value("LoraScale"),System.Globalization.NumberStyles.Float,System.Globalization.CultureInfo.InvariantCulture,out scale)||double.IsNaN(scale)||double.IsInfinity(scale)||scale< -8||scale>8)throw new Exception("LoRA 强度必须是 -8 到 8 之间的有限数字。");
            if(!File.Exists(Value("LoraPath"))&&!Directory.Exists(Value("LoraPath")))throw new Exception("请选择存在的 LoRA 文件或 PEFT 目录。");
            if(Value("DenseSame")!="开启")throw new Exception("LoRA 需要启用 Native 同时用于 Dense。");
        }
        if(!File.Exists(Python()))throw new Exception("找不到 Python 程序。");
    }
    string[] PresetValues(int mode){
        if(mode==0)return flags.Select(k=>"自动").Concat(new[]{"auto","auto","auto"}).ToArray();
        string opt=mode==1?"开启":"关闭";
        return new[]{opt,opt,opt,"开启","开启","开启",opt,"开启",mode==1?"2":"1","4",mode==1?"2":"4"};
    }
    string[] Tunables(){return flags.Concat(new[]{"R","DR","MinB"}).ToArray();}
    void Preset(int mode){foreach(var key in Tunables())SetValue(key,key=="R"||key=="DR"||key=="MinB"?"auto":"自动");SetValue("RdnaPreset",mode==1?"fast":mode==2?"strict":"auto");if(mode!=0)SetValue("KV","nvfp4");UpdatePreset();}
    void UpdatePreset(){if(!inputs.ContainsKey("RdnaPreset"))return;string preset=Value("RdnaPreset");var v=Tunables().Select(Value).ToArray();Text("Preset").Text=preset=="fast"?"Fast":preset=="strict"?"Strict":PresetValues(0).SequenceEqual(v)?"引擎默认":"Custom · 自定义";}
    void AddPath(string key,string label,string panel="Paths"){
        var row=new DockPanel{Margin=new Thickness(0,0,0,8)};var b=new Button{Content="浏览…"};DockPanel.SetDock(b,Dock.Right);row.Children.Add(b);
        row.Children.Add(new TextBlock{Width=120,Text=label,VerticalAlignment=VerticalAlignment.Center});
        var box=new TextBox{Name=key};row.Children.Add(box);inputs[key]=box;defaults[key]="";Get<StackPanel>(panel).Children.Add(row);
        b.Click+=(s,e)=>Guard(()=>{bool folder=key=="Pack"||key=="MtpDir"||key=="Tokenizer";string chosen=folder?Folder():Browse(key=="PythonExe"||key=="Reader"?"exe":key=="Profile"?"bin":key=="QwenDraftPack"?"pack":"gguf");if(chosen!=null)box.Text=chosen;});
    }
    string Folder(){using(var d=new Forms.FolderBrowserDialog{SelectedPath=root})return d.ShowDialog()==Forms.DialogResult.OK?d.SelectedPath:null;}
    string Browse(string ext){var d=new Microsoft.Win32.OpenFileDialog{Filter=ext+"|*."+ext};return d.ShowDialog(w)==true?d.FileName:null;}
    void UpdateModel(){
        if((IsGlimmer&&inputs.ContainsKey("GlimmerModel"))||(IsLlama&&inputs.ContainsKey("LlamaModel"))){
            string filePath=Value(IsGlimmer?"GlimmerModel":"LlamaModel");
            modelName=filePath==""?(IsGlimmer?"Muse-Glimmer":"llama.cpp"):Path.GetFileNameWithoutExtension(filePath);quant="GGUF";
            Text("ModelTitle").Text=modelName;Text("Quant").Text=quant;Text("ModelFile").Text=filePath;
            Text("Quant").ToolTip=Text("ModelTitle").ToolTip=filePath;
            if(server==null)Text("Summary").Text=Value("BackendKind")+"\n"+modelName;
            return;
        }
        modelName=qwenName;
        if(root==""||!inputs.ContainsKey("Native"))return;
        string native=Value("Native");if(native==""||native.Equals(FileAt("dense40-gsq3xxs.gguf"),StringComparison.OrdinalIgnoreCase)){Identify(root);return;}
        if(!File.Exists(native)){Text("Quant").Text=I18n.Translate("待确认");Text("ModelTitle").Text=modelName+"   /   "+Text("Quant").Text;Text("ModelFile").Text="Native   "+native;return;}
        string folder=Path.GetDirectoryName(native);
        string original=Path.Combine(folder??"","source.txt");
        string file=native;
        try{if(File.Exists(original)){string raw=File.ReadAllText(original).Trim();if(File.Exists(raw))file=raw;}}catch(IOException){}catch(UnauthorizedAccessException){}
        string name=Regex.Replace(Path.GetFileNameWithoutExtension(file),@"(?i)^trunk40-|-\d+-of-\d+$","");
        quant=name.StartsWith(modelName+"-",StringComparison.OrdinalIgnoreCase)?name.Substring(modelName.Length+1):name;
        Text("Quant").Text=quant;Text("ModelTitle").Text=modelName+"   /   "+quant;
        Text("Quant").ToolTip=Text("ModelTitle").ToolTip=native;Text("ModelFile").Text="Native   "+native;
        if(server==null)Text("Summary").Text="引擎     Kickskii RDNA2\n模型     "+modelName;
    }
    string bundledModel;
    void RestoreBundled(){
        foreach(string k in paths)SetValue(k,"");
        SetValue("QwenDraftPack","");
        Box("Model").Text=bundledModel;
        foreach(var k in new[]{"PleOn","MtpOn","DenseSame","Vision"})SetValue(k,defaults[k]);
        Message("已恢复随包模型路径。");
    }
    static string Unique(System.Collections.Generic.IEnumerable<string> files){
        var found=files.Take(2).ToArray();return found.Length==1?found[0]:null;
    }
    void DetectMtp(string dir){
        SetValue("MtpDir",Unique(Directory.GetDirectories(dir,"*mtp*"))??"");
        if(Value("MtpOn")!="DFlash2")SetValue("MtpOn",Value("MtpDir")==""?"关闭":"开启");
    }
    void Detect(string dir){
        if(Path.GetFullPath(dir).Equals(Path.GetFullPath(root),StringComparison.OrdinalIgnoreCase)){
            var rootFiles=Directory.GetFiles(dir,"*.gguf").Where(p=>Regex.IsMatch(Path.GetFileName(p),"(?i)^(trunk|dense)")).OrderBy(p=>Path.GetFileName(p).StartsWith("dense40-",StringComparison.OrdinalIgnoreCase)?0:1).ToArray();
            if(rootFiles.Length==0)throw new Exception("后端目录中没有已准备的模型文件。");
            string rNative=rootFiles[0];
            string rPack=Path.Combine(root,"pack");
            SetValue("Native",rNative);SetValue("Pack",Directory.Exists(rPack)?rPack:"");SetValue("Tokenizer",Directory.Exists(Path.Combine(rPack,"tokenizer"))?Path.Combine(rPack,"tokenizer"):"");
            SetValue("Profile",Directory.GetFiles(root,"*expert-profile*.bin").FirstOrDefault()??"");
            DetectMtp(root);
            string rRaw=null,rOrigin=null;
            string rSource=Path.Combine(root,"source.txt");
            if(File.Exists(rSource)){try{rRaw=File.ReadAllText(rSource).Trim();}catch(IOException){}}
            if(rRaw==null||!File.Exists(rRaw)){
                rRaw=null;
                string modelDir=Box("Model").Text.Trim().Trim('"');
                if(modelDir!=""&&Directory.Exists(modelDir)){
                    try{rRaw=FindRawShard(modelDir);}catch(Exception){rRaw=null;}
                }
            }
            if(rRaw!=null)rOrigin=Path.GetDirectoryName(rRaw);
            if(rOrigin==null&&Value("Ple")!=""&&File.Exists(Value("Ple")))rOrigin=Path.GetDirectoryName(Value("Ple"));
            if(rOrigin==null&&Value("Projector")!=""&&File.Exists(Value("Projector")))rOrigin=Path.GetDirectoryName(Value("Projector"));
            string rPle=null,rProjector=null;
            if(rOrigin!=null){
                if(rRaw!=null){
                    string rStem=Regex.Replace(Path.GetFileNameWithoutExtension(rRaw),@"(?i)-00001-of-\d+$","");
                    rPle=Unique(Directory.GetFiles(rOrigin,rStem+"-00002-of-*.gguf"));
                }else{
                    rPle=Unique(Directory.GetFiles(rOrigin,"*.gguf").Where(p=>Regex.IsMatch(Path.GetFileName(p),"(?i)^(ngram|ple-)")));
                }
                rProjector=Unique(Directory.GetFiles(rOrigin,"mmproj*.gguf"));
            }
            if(rPle==null&&Value("Ple")!=""&&File.Exists(Value("Ple")))rPle=Value("Ple");
            if(rProjector==null&&Value("Projector")!=""&&File.Exists(Value("Projector")))rProjector=Value("Projector");
            SetValue("Ple",rPle??"");SetValue("PleOn",rPle==null?"关闭":"开启");
            SetValue("Projector",rProjector??"");SetValue("Vision",rProjector==null?"关闭":"开启");
            Message("已识别已准备的模型。");
            return;
        }
        var candidates=Directory.GetFiles(dir,"*.gguf").Where(p=>Regex.IsMatch(Path.GetFileName(p),"(?i)^(trunk|dense)")).ToArray();
        if(candidates.Length==0)candidates=Directory.GetDirectories(dir).SelectMany(d=>Directory.GetFiles(d,"*.gguf")).Where(p=>Regex.IsMatch(Path.GetFileName(p),"(?i)^(trunk|dense)")).ToArray();
        if(candidates.Length>1)candidates=candidates.Where(p=>Path.GetFileName(p).StartsWith("dense40-",StringComparison.OrdinalIgnoreCase)).ToArray();
        if(candidates.Length>1)throw new Exception("存在多个模型，请选择单个量化目录或手动指定 Native。");
        string native=Unique(candidates);
        if(native==null)throw new Exception("未在此目录找到已准备的 trunk 或 dense GGUF。");
        dir=Path.GetDirectoryName(native);
        string pack=Path.Combine(dir,"pack");string source=Path.Combine(dir,"source.txt");
        string raw=File.Exists(source)?File.ReadAllText(source).Trim():"";
        string origin=File.Exists(raw)?Path.GetDirectoryName(raw):dir;
        if(Value("Native")=="")bundledModel=Box("Model").Text;
        SetValue("Native",native);SetValue("Pack",Directory.Exists(pack)?pack:"");SetValue("Tokenizer",Directory.Exists(Path.Combine(pack,"tokenizer"))?Path.Combine(pack,"tokenizer"):"");
        SetValue("Profile",Directory.GetFiles(dir,"*expert-profile*.bin").FirstOrDefault()??"");
        DetectMtp(dir);
        SetValue("Projector",Unique(Directory.GetFiles(origin,"mmproj*.gguf"))??"");
        var stem=Regex.Replace(Path.GetFileNameWithoutExtension(File.Exists(raw)?raw:native),@"(?i)^(trunk|dense)\d*-|-00001-of-\d+$","");
        var ple=Unique(Directory.GetFiles(origin,"*.gguf").Where(p=>Path.GetFileName(p).StartsWith(stem+"-00002-of-",StringComparison.OrdinalIgnoreCase)));
        if(ple==null)ple=Unique(Directory.GetFiles(origin,"*.gguf").Where(p=>Regex.IsMatch(Path.GetFileName(p),"(?i)^(ngram|ple-)")));
        SetValue("Ple",ple??"");SetValue("PleOn",ple==null?"关闭":"开启");SetValue("Vision",Value("Projector")==""?"关闭":"开启");
        Message("已识别模型目录，请核对各分片与路径。");
    }
    static Settings ReadConfig(string file){
        var data=Read<Obj>(file);
        if(data.ContainsKey("KV")||data.ContainsKey("BackendKind"))return Read<Settings>(file);
        if(data.ContainsKey("args")&&!data.ContainsKey("fields"))return ReadRun(data);
        var fields=data.ContainsKey("fields")?data["fields"] as Obj:data;
        if(fields==null||!fields.ContainsKey("kv"))throw new Exception("请选择 strata-hybrid 配置或原版 launcher_state.json。");
        var result=new Settings();
        string map="pack:Pack trunk:Native use_dense_same:DenseSame ple:Ple no_ple:PleOn ple_io:PleIo profile:Profile mtp:MtpDir enable_mtp:MtpOn spec:Spec spec_min_p:Threshold tokenizer:Tokenizer mmproj:Projector vision_exe:Reader enable_vision:Vision python:PythonExe kv:KV max_ctx:Context kv_res:Resident prefill:Prefill vram_res:Reserve conv_cache:Cache effort:Effort arena_pin:Pin ram_keep:Keep expdec_r:R expdec_dr:DR expdec_minb:MinB host:Host port:Port open_browser:Browser experimental:Experimental prefill_mmq:Mmq dense_i8:Dense proven_safe:Proven expdec:Expdec expdec_down:Down mtp_head_proxy:Proxy sh_stream_off:StreamOff deterministic:Deterministic";
        foreach(var pair in map.Split(' ')){
            var keys=pair.Split(':');object v;if(!fields.TryGetValue(keys[0],out v)||v==null)continue;
            string value=v is bool?(((bool)v!=(keys[0]=="no_ple"))?"开启":"关闭"):Convert.ToString(v,System.Globalization.CultureInfo.InvariantCulture);
            if(keys[0]=="effort"&&value=="off")value="none";
            result[keys[1]]=value;
        }
        if(result.ContainsKey("Reader")&&result["Reader"].EndsWith("-hip.exe",StringComparison.OrdinalIgnoreCase)&&result.ContainsKey("Vision")&&result["Vision"]=="开启")result["Vision"]="HIP";
        return result;
    }
    static Settings ReadRun(Obj data){
        object kind;
        string backend=data.TryGetValue("backend_kind",out kind)?Convert.ToString(kind):null;
        if(backend=="strata-glimmer"||(string.IsNullOrEmpty(backend)&&V(data,"arch")=="muse-glimmer")){
            var saved=Section(data,"strata_hybrid_settings");
            if(saved.Count>0)return saved.ToDictionary(p=>p.Key,p=>Convert.ToString(p.Value,System.Globalization.CultureInfo.InvariantCulture));
            var glimmer=new Settings{{"BackendKind","strata-glimmer"}};
            var ga=((System.Collections.IEnumerable)data["args"]).Cast<object>().Select(Convert.ToString).ToList();
            foreach(string pair in "model:GlimmerModel ctx:GlimmerContext capacity:GlimmerContext kv:GlimmerKV kv-swa:GlimmerSwaKV draft:GlimmerDraftModel draft-k:GlimmerDraftK mmproj:GlimmerProjector vision-mode:GlimmerVision suffix:GlimmerSuffix host-selector:GlimmerHostSelector cpu-ffn:GlimmerCpuFfn slot-cache-mib:GlimmerSlotCache".Split(' ')){
                var keys=pair.Split(':');int i=ga.IndexOf("--"+keys[0]);if(i>=0&&i+1<ga.Count)glimmer[keys[1]]=ga[i+1];
            }
            glimmer["GlimmerDrafting"]=glimmer.ContainsKey("GlimmerDraftModel")?"dflash2":"off";
            if(!glimmer.ContainsKey("GlimmerProjector"))glimmer["GlimmerVision"]="off";
            else if(!glimmer.ContainsKey("GlimmerVision"))glimmer["GlimmerVision"]="auto";
            foreach(string pair in "host:Host port:Port reasoning_effort:Effort reasoning_budget_tokens:Budget".Split(' ')){
                var keys=pair.Split(':');if(data.ContainsKey(keys[0]))glimmer[keys[1]]=V(data,keys[0]);
            }
            if(!glimmer.ContainsKey("Effort")&&data.ContainsKey("effort"))glimmer["Effort"]=V(data,"effort");
            if(glimmer.ContainsKey("Effort")&&glimmer["Effort"]=="off")glimmer["Effort"]="none";
            var sampling=Section(data,"sampling");foreach(string key in new[]{"temperature","top_p","top_k","seed"})
                if(sampling.ContainsKey(key))glimmer[key]=Convert.ToString(sampling[key],System.Globalization.CultureInfo.InvariantCulture);
            var env=Section(data,"env");if(env.ContainsKey("STRATA_GLIMMER_PA_RDNA2"))glimmer["GlimmerRdna2Attention"]=V(env,"STRATA_GLIMMER_PA_RDNA2");
            int chunk=ga.IndexOf("--prefill-chunk");
            if(V(env,"GLIMMER_KV_FLASH_FP32")=="1"&&V(env,"GLIMMER_IQ_REPACK")=="0"&&chunk>=0&&chunk+1<ga.Count){
                bool int8=V(env,"GLIMMER_RDNA2_PREFILL")=="1";
                if(int8&&V(env,"GLIMMER_PROMPT_DOT2")=="1"&&(ga[chunk+1]=="512"||ga[chunk+1]=="1536")){
                    glimmer["GlimmerPrefill"]="dot2-"+ga[chunk+1];
                    // Raw engine configs without a duty inherit the safe manager default.
                    // Manager exports preserve explicit 100% in strata_hybrid_settings above.
                }else if(ga[chunk+1]=="512")glimmer["GlimmerPrefill"]=int8?"int8-512":"fp32-512";
            }
            if(env.ContainsKey("GLIMMER_LONG_PREFILL_DUTY"))glimmer["GlimmerLongPrefillDuty"]=V(env,"GLIMMER_LONG_PREFILL_DUTY");
            return glimmer;
        }
        if(backend=="llama.cpp"){
            var saved=Section(data,"strata_hybrid_settings");
            if(saved.Count>0)return saved.ToDictionary(p=>p.Key,p=>Convert.ToString(p.Value,System.Globalization.CultureInfo.InvariantCulture));
            return new Settings{{"BackendKind","llama.cpp"},{"LlamaModel",V(data,"model")},{"LlamaContext",V(data,"context")}};
        }
        var result=new Settings{{"BackendKind","strata"}};
        var args=((System.Collections.IEnumerable)data["args"]).Cast<object>().Select(x=>Convert.ToString(x,System.Globalization.CultureInfo.InvariantCulture)).ToList();
        int draft=args.IndexOf("--draft");
        bool external=draft>=0&&draft+1<args.Count&&args[draft+1]=="dflash2";
        string spec=external?"draft-model:QwenDraftPack spec:QwenDraftWindow draft-conf:QwenDraftConf":"mtp:MtpDir spec:Spec spec-min-p:Threshold";
        foreach(var pair in ("pack:Pack native:Native ple-gguf:Ple ple-io:PleIo expert-profile:Profile kv:KV max-context:Context kv-resident:Resident prefill:Prefill vram-reserve-mib:Reserve conversation-cache-mib:Cache conversation-cache-slots:Slots prompt-cache:PromptCache prompt-cache-every:CacheEvery "+spec).Split(' ')){
            var keys=pair.Split(':');int i=args.IndexOf("--"+keys[0]);if(i>=0&&i+1<args.Count)result[keys[1]]=args[i+1];
        }
        if(external&&result.ContainsKey("QwenDraftWindow")&&!new[]{"2","3","4","5","6","7","8"}.Contains(result["QwenDraftWindow"]))
            throw new Exception("QwenDraftWindow: 2–8");
        if(result.ContainsKey("Slots")&&result["Slots"]=="0")result.Remove("Slots");
        result["DenseSame"]=args.Contains("--native-dense-gguf")?"开启":"关闭";
        result["PleOn"]=args.Contains("--no-ple")?"关闭":"开启";
        if(!external&&data.ContainsKey("qwen4_mtp"))result["MtpDir"]=V(data,"qwen4_mtp");
        result["MtpOn"]=external?"DFlash2":result.ContainsKey("MtpDir") && result["MtpDir"]!="" && V(data,"qwen4_mtp_mode")!="off"?"开启":"关闭";
        result["Deterministic"]=args.Contains("--deterministic")?"开启":"关闭";
        result["CacheTail"]=args.Contains("--prompt-cache-tail")?"开启":"关闭";
        result["CacheSpread"]=args.Contains("--prompt-cache-spread")?"开启":"关闭";
        result["Vision"]="关闭";
        foreach(string name in new[]{"root","env","vision"}){
            Obj src=name=="root"?data:data.ContainsKey(name)?data[name] as Obj:null;if(src==null)continue;
            string map=name=="root"?"tokenizer:Tokenizer host:Host port:Port effort:Effort reasoning_effort:Effort reasoning_budget_tokens:Budget open_browser:Browser qwen4_mtp_spec:Spec qwen4_mtp_min_p:Threshold":name=="vision"?"mmproj:Projector exe:Reader threads:Threads max_tokens:ImageTokens":"EXPDEC_R:R EXPDEC_DR:DR EXPDEC_MINB:MinB RAM_KEEP_GIB:Keep ARENA_PIN_GIB:Pin GFX103X_EXPERIMENTAL:Experimental GFX103_DEFAULTS:Experimental PREFILL_MMQ:Mmq DENSE_I8:Dense ROUTE_WIN:Proven EXPDEC:Expdec EXPDEC_DOWN:Down MTP_HEAD_PROXY:Proxy SH_STREAM:StreamOff";
            if(name=="vision")result["Vision"]=src.ContainsKey("gpu")&&Equals(src["gpu"],true)?"HIP":"开启";
            foreach(var pair in map.Split(' ')){
                var keys=pair.Split(':');object val;if(!src.TryGetValue((name=="env"?"STRATA_":"")+keys[0],out val)||val==null)continue;
                if(external&&(keys[1]=="Spec"||keys[1]=="Threshold"))continue;
                string value=Convert.ToString(val,System.Globalization.CultureInfo.InvariantCulture);
                if(name=="env"&&flags.Contains(keys[1]))value=(value=="1")!=(keys[1]=="StreamOff")?"开启":"关闭";
                if(keys[1]=="Browser")value=Equals(val,true)?"开启":"关闭";
                if(keys[1]=="Effort"&&value=="off")value="none";
                result[keys[1]]=value;
            }
        }
        if(data.ContainsKey("strata_hybrid_lora")){
            var lora=data["strata_hybrid_lora"] as Obj;
            if(lora!=null){result["LoraOn"]="开启";result["LoraPath"]=V(lora,"path");result["LoraScale"]=V(lora,"scale");result["Pack"]=V(lora,"source_pack");result["Native"]=V(lora,"source_native");result["Tokenizer"]=V(lora,"source_tokenizer");}
        }
        return result;
    }
    const string MissingGlimmer="此配置需要 strata-glimmer。请退出管理器，将同版本附加包解压到管理器所在目录，再重新打开。";
    void ApplyImported(Settings cfg){
        if(cfg.ContainsKey("BackendKind")&&cfg["BackendKind"]=="strata-glimmer"&&!((ComboBox)inputs["BackendKind"]).Items.Contains("strata-glimmer"))
            throw new Exception(MissingGlimmer);
        Apply(cfg);if(cfg.ContainsKey("Model"))Box("Model").Text=cfg["Model"];SelectPage(0);Message("已载入配置，保存后生效。");
    }
    void ImportConfig(){
        string file=Browse("json");if(file==null)return;
        ApplyImported(ReadConfig(file));
    }
    void ExportConfig(){
        var d=new Microsoft.Win32.SaveFileDialog{Filter=I18n.Translate("管理器配置|*.json|后端运行配置|*.json"),FileName="strata-hybrid.json"};
        if(d.ShowDialog(w)!=true)return;
        var cfg=inputs.Keys.ToDictionary(k=>k,k=>Value(k));cfg["Model"]=Box("Model").Text;
        if(d.FilterIndex==1){Write(d.FileName,Json(cfg));Message("已导出配置。");return;}
        ValidateAdvanced();string temp=Path.GetTempFileName();
        try{
            File.WriteAllText(temp,Json(cfg));
            var info=new ProcessStartInfo(Python(),"-I -X utf8 launch.py --export \""+temp+"\" \""+d.FileName+"\""){WorkingDirectory=root,UseShellExecute=false,CreateNoWindow=true,RedirectStandardError=true,StandardErrorEncoding=System.Text.Encoding.UTF8};
            info.EnvironmentVariables["STRATA_HYBRID_LANGUAGE"]=I18n.Language;
            using(var p=Process.Start(info)){string err=p.StandardError.ReadToEnd();p.WaitForExit();if(p.ExitCode!=0)throw new Exception(err.Trim().Split('\n').Last());}
            Message("已导出引擎配置。");
        }finally{File.Delete(temp);}
    }
    void Prepare(){
        string file=Browse("gguf");if(file==null)return;var dir=Folder();if(dir==null)return;
        if(Directory.EnumerateFileSystemEntries(dir).Any())throw new Exception("请选择一个空的输出目录。");
        Tool(Python(),"-X utf8 -u launch.py --prepare \""+file+"\" \""+dir+"\"",()=>{Detect(dir);SelectPage(3);});
    }
    void ConvertQwenDraft(){
        string source=Browse("safetensors");if(source==null)return;
        var save=new Microsoft.Win32.SaveFileDialog{Filter="DFlash2|*.pack",DefaultExt=".pack",
            FileName="Qwen4-DFlash2.q4_0.pack",InitialDirectory=Path.GetDirectoryName(source),OverwritePrompt=false};
        if(save.ShowDialog(w)!=true)return;
        string output=save.FileName;
        if(File.Exists(output)||Directory.Exists(output)||!output.EndsWith(".pack",StringComparison.OrdinalIgnoreCase))
            throw new Exception("请指定新的 .pack 文件。");
        Tool(FileAt("runtime/python.exe"),"-I -B -X utf8 -u launch.py --prepare-qwen-draft \""+source+"\" \""+output+"\"",
            ()=>{SetValue("QwenDraftPack",output);SelectPage(0);Message("转换完成。请检查配置并保存。");});
    }
    Process utility;
    IntPtr toolJob;
    async void Tool(string file,string args,Action done=null,Action<int> after=null){
        if(utility!=null){Message("已有工具运行中。");return;}
        try{
            string path=FileAt(file);if(!File.Exists(path))throw new FileNotFoundException(path);
            bool bat=path.EndsWith(".bat");
            var start=new ProcessStartInfo(bat?Environment.GetEnvironmentVariable("ComSpec"):path,bat?"/d /s /c \"\""+path+"\"\"":args){WorkingDirectory=root,UseShellExecute=false,CreateNoWindow=true,RedirectStandardOutput=true,RedirectStandardError=true};
            start.EnvironmentVariables["PATH"]=FileAt("bin")+";"+FileAt("bin/rocm/bin")+";"+start.EnvironmentVariables["PATH"];
            start.EnvironmentVariables["STRATA_HYBRID_LANGUAGE"]=I18n.Language;
            if(path.EndsWith("python.exe",StringComparison.OrdinalIgnoreCase))start.StandardOutputEncoding=start.StandardErrorEncoding=System.Text.Encoding.UTF8;
            engineLog=false;Btn("SwitchLog").Content="查看引擎日志";SelectPage(2);Message("工具运行中…");
            using(var proc=new Process{StartInfo=start}){
                utility=proc;State();DataReceivedEventHandler handler=(s,e)=>{if(e.Data!=null)w.Dispatcher.BeginInvoke(new Action(()=>Append(e.Data)));};
                proc.OutputDataReceived+=handler;proc.ErrorDataReceived+=handler;
                toolJob=CreateJobObject(IntPtr.Zero,null);var limits=new byte[144];limits[17]=32;
                if(toolJob==IntPtr.Zero||!SetInformationJobObject(toolJob,9,limits,limits.Length))throw new Exception("无法创建工具作业。");
                proc.Start();if(!AssignProcessToJobObject(toolJob,proc.Handle)&&!proc.HasExited){proc.Kill();throw new Exception("无法管理工具进程。");}
                proc.BeginOutputReadLine();proc.BeginErrorReadLine();
                await System.Threading.Tasks.Task.Run(()=>proc.WaitForExit());
                if(after!=null)after(proc.ExitCode);
                if(proc.ExitCode!=0)throw new Exception("工具退出码 "+proc.ExitCode+"，请查看日志。");
                Message("操作完成。");if(done!=null)done();
            }
        }catch(Exception e){Message(e.Message);}finally{if(toolJob!=IntPtr.Zero){CloseHandle(toolJob);toolJob=IntPtr.Zero;}utility=null;State();if(w.FindName("SetupState")!=null)RefreshSetupState();}
    }
}
