using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading.Tasks;
using System.Windows.Controls;

partial class Manager {
    bool settingUp;
    DateTime rocCacheAt=DateTime.MinValue,privCacheAt=DateTime.MinValue;
    string rocTable="",rocProbe="";
    bool privReady;

    void SetupControls(){
        Bind("Setup",()=>{var t=SetupAll();});
        Bind("Recheck",()=>{rocCacheAt=DateTime.MinValue;privCacheAt=DateTime.MinValue;RefreshSetupState();});
    }

    static string Mark(bool ok){return ok?"[完成]":"[待办]";}

    void RefreshSetupState(){
        if(w.FindName("SetupState")==null)return;
        if(root==""||!Directory.Exists(root)){
            Text("SetupState").Text="请先在「启动配置」选择可用的后端目录。";
            Text("SetupHint").Text="";
            return;
        }
        if(IsLlama){Text("SetupState").Text=Mark(RuntimeOk())+" llama.cpp · HIP 7.2 / CPU\n"+I18n.Translate("选择原始 GGUF，直接检查并启动，无需标定或转换。");Text("SetupHint").Text=I18n.Translate("Strata 的一键配置、大页授权和模型准备不适用于此后端。");return;}
        if(IsGlimmer){Text("SetupState").Text=Mark(RuntimeOk())+" strata-glimmer · HIP 7.2\n"+I18n.Translate("选择 Muse-Glimmer GGUF 及可选的草稿、视觉文件。");Text("SetupHint").Text=I18n.Translate("Glimmer 不使用 QWEN4 的 Pack、PLE/MTP 目录或 rocBLAS 标定。");return;}
        bool run=RuntimeOk(),roc=RocblasTable()!="",active=LargePageReady(),model=ModelReady();
        bool wantLarge=Value("LargePages")!="关闭",granted=LargePageGranted();
        string largeLine=!wantLarge?"[已关闭] 大页优化"
            :active?"[完成] 大页优化（当前会话已启用）"
            :granted?"[已授权] 大页优化（重新登录后生效）"
            :Mark(false)+" 大页优化（默认开启）";
        bool largeOk=!wantLarge||active||granted;
        Text("SetupState").Text=
            Mark(run)+" 运行库\n"+
            Mark(roc)+" 显卡 rocBLAS 标定"+RocblasDesc()+"\n"+
            largeLine+"\n"+
            Mark(model)+" 模型准备";
        Text("SetupHint").Text=(run&&roc&&largeOk&&model)
            ?"准备完成：回到「启动配置」点击「启动服务」。"
            :"点击「一键配置」，自动完成剩余步骤。大页批处理会请求管理员授权，首次启用需重新登录 Windows 后生效。";
        Text("LargeState").Text=LargePageState()+"。大页优化默认开启，修改权限后重新登录生效。";
    }

    string LargeMarker(){
        return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"Strata","large-pages-granted");
    }
    bool LargePageGranted(){
        try{return File.Exists(LargeMarker());}catch(Exception){return false;}
    }
    void MarkLargeGranted(){
        try{
            string marker=LargeMarker();
            Directory.CreateDirectory(Path.GetDirectoryName(marker));
            File.WriteAllText(marker,DateTime.Now.ToString("o"));
        }catch(Exception){}
    }

    string RocblasDesc(){
        var m=Regex.Match(rocProbe,@"device_arch=(\S+)\s+mp=(\d+)");
        return m.Success?"（"+m.Groups[1].Value+"）":"";
    }

    static bool HasGlimmer(string directory){
        return new[]{"runtime/python.exe","glimmer_support.py","glimmer/strata-glimmer.exe","glimmer/amdhip64_7.dll","glimmer/terminal/serve/server.py"}
            .All(f=>File.Exists(Path.Combine(directory,f)));
    }
    void SetBackendChoices(bool glimmer){
        ((ComboBox)inputs["BackendKind"]).ItemsSource=glimmer?new[]{"strata","llama.cpp","strata-glimmer"}:new[]{"strata","llama.cpp"};
    }
    bool RuntimeOk(){
        if(root==""||!Directory.Exists(root))return false;
        if(IsLlama)return new[]{"runtime/python.exe","llama_support.py","llama/llama-server.exe","llama/ggml-hip.dll","llama/amdhip64_7.dll","llama/rocblas.dll","llama/llama-server-impl.dll"}.All(f=>File.Exists(FileAt(f)));
        if(IsGlimmer)return HasGlimmer(root);
        string[] need={"bin/strata.exe","bin/amdhip64_7.dll","bin/rocm/bin/rocblas.dll","bin/tune_rocblas.exe","runtime/python.exe","terminal/serve/server.py"};
        return need.All(f=>File.Exists(FileAt(f)));
    }

    bool LargePageReady(){
        if((DateTime.Now-privCacheAt).TotalSeconds<30)return privReady;
        privCacheAt=DateTime.Now;privReady=false;
        try{
            var info=new ProcessStartInfo(Path.Combine(Environment.SystemDirectory,"whoami.exe"),"/priv"){UseShellExecute=false,CreateNoWindow=true,RedirectStandardOutput=true};
            using(var p=Process.Start(info)){
                string output=p.StandardOutput.ReadToEnd();p.WaitForExit();
                if(p.ExitCode==0)privReady=output.Contains("SeLockMemoryPrivilege");
            }
        }catch(System.ComponentModel.Win32Exception){}
        return privReady;
    }

    bool BackendPrepared(){
        if(root==""||!Directory.Exists(root))return false;
        bool native=Directory.GetFiles(root,"*.gguf").Any(p=>Regex.IsMatch(Path.GetFileName(p),"(?i)^(trunk|dense)"));
        return native&&File.Exists(FileAt("pack/index.txt"))&&File.Exists(FileAt("pack/dense.bin"))&&File.Exists(FileAt("mtp-rt-blk40/experts.bin"))&&File.Exists(FileAt("expert-profile-40x256.bin"));
    }

    bool ModelReady(){
        if(BackendPrepared())return true;
        string native=Value("Native");
        return native!=""&&File.Exists(native);
    }

    string ProbeRocblas(){
        if(!File.Exists(FileAt("bin/tune_rocblas.exe")))return "";
        try{
            var psi=new ProcessStartInfo(FileAt("bin/tune_rocblas.exe"),"--probe"){WorkingDirectory=root,UseShellExecute=false,CreateNoWindow=true,RedirectStandardOutput=true,RedirectStandardError=true};
            psi.EnvironmentVariables["PATH"]=FileAt("bin")+";"+FileAt("bin/rocm/bin")+";"+psi.EnvironmentVariables["PATH"];
            using(var p=Process.Start(psi)){
                var stdout=p.StandardOutput.ReadToEndAsync();
                var stderr=p.StandardError.ReadToEndAsync();
                if(!p.WaitForExit(5000)){
                    if(!p.HasExited)p.Kill();
                    return "";
                }
                if(p.ExitCode!=0||!Task.WaitAll(new Task[]{stdout,stderr},1000))return "";
                return stdout.Result+" "+stderr.Result;
            }
        }catch(Exception){return "";}
    }

    string RocblasTable(){
        if((DateTime.Now-rocCacheAt).TotalSeconds<20)return rocTable;
        rocCacheAt=DateTime.Now;rocTable="";
        rocProbe=ProbeRocblas();
        var m=Regex.Match(rocProbe,@"device_arch=(\S+)\s+mp=(\d+)\s+rocblas_version=(\S+)");
        if(!m.Success)return "";
        string name=m.Groups[1].Value+"-mp"+m.Groups[2].Value+"-rocblas-"+m.Groups[3].Value+".txt";
        string inBin=FileAt("bin/"+name);
        string inCache=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"Strata","cache",name);
        if(RocblasV2(inBin)){rocTable=inBin;return rocTable;}
        if(RocblasV2(inCache)){try{File.Copy(inCache,inBin,true);rocTable=inBin;return rocTable;}catch(IOException){}catch(UnauthorizedAccessException){}}
        return "";
    }
    internal static bool RocblasV2(string path){return File.Exists(path)&&File.ReadLines(path).Take(20).Any(line=>line.StartsWith("STRATA_ROCBLAS_TUNING_V2 ",StringComparison.Ordinal));}

    string FindRawShard(string dir){
        var shards=Directory.GetFiles(dir,"*-00001-of-*.gguf").Where(p=>!Path.GetFileName(p).StartsWith("mmproj",StringComparison.OrdinalIgnoreCase)).ToArray();
        if(shards.Length==0)shards=Directory.GetDirectories(dir).SelectMany(d=>Directory.GetFiles(d,"*-00001-of-*.gguf")).Where(p=>!Path.GetFileName(p).StartsWith("mmproj",StringComparison.OrdinalIgnoreCase)).ToArray();
        if(shards.Length>1)throw new Exception("模型目录中存在多个原始量化，请手动点击「准备 GGUF…」并选择所需的第一片。");
        return shards.FirstOrDefault();
    }

    void Step(string s){
        Message(s);
        Append("== "+s+" ==");
    }

    void MovePrepared(string stage){
        foreach(string source in Directory.GetFileSystemEntries(stage)){
            string target=Path.Combine(root,Path.GetFileName(source));
            if(Directory.Exists(target))Directory.Delete(target,true);else if(File.Exists(target))File.Delete(target);
            if(Directory.Exists(source))Directory.Move(source,target);else File.Move(source,target);
        }
        Directory.Delete(stage,true);
    }

    async Task<int> Exec(string file,string args,bool fatal=true){
        string path=FileAt(file);
        if(!File.Exists(path))throw new FileNotFoundException("找不到工具："+path);
        bool bat=path.EndsWith(".bat",StringComparison.OrdinalIgnoreCase);
        var start=new ProcessStartInfo(bat?Environment.GetEnvironmentVariable("ComSpec"):path,bat?"/d /s /c \"\""+path+"\"\"":args){WorkingDirectory=root,UseShellExecute=false,CreateNoWindow=true,RedirectStandardOutput=true,RedirectStandardError=true};
        start.EnvironmentVariables["PATH"]=FileAt("bin")+";"+FileAt("bin/rocm/bin")+";"+start.EnvironmentVariables["PATH"];
        start.EnvironmentVariables["STRATA_HYBRID_LANGUAGE"]=I18n.Language;
        if(path.EndsWith("python.exe",StringComparison.OrdinalIgnoreCase))start.StandardOutputEncoding=start.StandardErrorEncoding=Encoding.UTF8;
        using(var proc=new Process{StartInfo=start}){
            utility=proc;State();
            DataReceivedEventHandler handler=(s,e)=>{
                if(e.Data==null)return;
                var disp=w.Dispatcher;
                if(disp.CheckAccess())Append(e.Data);else disp.BeginInvoke(new Action(()=>Append(e.Data)));
            };
            proc.OutputDataReceived+=handler;proc.ErrorDataReceived+=handler;
            toolJob=CreateJobObject(IntPtr.Zero,null);var limits=new byte[144];limits[17]=32;
            if(toolJob==IntPtr.Zero||!SetInformationJobObject(toolJob,9,limits,limits.Length))throw new Exception("无法创建工具作业。");
            proc.Start();
            if(!AssignProcessToJobObject(toolJob,proc.Handle)&&!proc.HasExited){proc.Kill();throw new Exception("无法管理工具进程。");}
            proc.BeginOutputReadLine();proc.BeginErrorReadLine();
            await Task.Run(()=>proc.WaitForExit());
            int code=proc.ExitCode;
            if(toolJob!=IntPtr.Zero){CloseHandle(toolJob);toolJob=IntPtr.Zero;}
            utility=null;State();
            if(code!=0&&fatal)throw new Exception("步骤失败（退出码 "+code+"）："+Path.GetFileName(file));
            return code;
        }
    }

    async Task SetupAll(){
        if(settingUp)return;
        if(root==""||!Directory.Exists(root)){Message("请先在「启动配置」选择后端目录。");return;}
        settingUp=true;Btn("Setup").IsEnabled=false;
        engineLog=false;Btn("SwitchLog").Content="查看引擎日志";console="";
        SelectPage(2);
        try{
            if(IsLlama){Save(false);await Exec(Python(),"-I -X utf8 launch.py --check");Message("llama.cpp 配置检查通过，可直接启动。");SelectPage(0);return;}
            if(IsGlimmer){Save(false);await Exec(Python(),"-I -X utf8 launch.py --check");Message("Glimmer 配置检查通过；真实推理兼容性由加载模型时确认。");SelectPage(0);return;}
            Step("1/5 检查运行库");
            if(!RuntimeOk())throw new Exception("后端文件不完整，请重新解压完整的发布包。");
            if(File.Exists(FileAt("bin/amd_comgr.dll.zip"))&&!File.Exists(FileAt("bin/amd_comgr.dll")))await Exec("bin/unpack_comgr.bat","");

            Step("2/5 显卡 rocBLAS 标定");
            rocCacheAt=DateTime.MinValue;
            if(RocblasTable()==""){
                Step("2/5 标定 rocBLAS（约 1–2 分钟，请勿关闭）");
                await Exec("bin/tune_rocblas.exe","--qwen4 --to-cache");
                rocCacheAt=DateTime.MinValue;
                if(RocblasTable()=="")throw new Exception("rocBLAS 标定未生成匹配本机显卡的调优表。");
            }
            Append("已就绪："+Path.GetFileName(RocblasTable()));

            Step("3/5 大页优化");
            privCacheAt=DateTime.MinValue;
            if(Value("LargePages")=="开启"&&!LargePageReady()&&!LargePageGranted()){
                Step("3/5 申请大页权限（将弹出管理员授权，重新登录后生效）");
                int grant=await Exec("bin/enable_large_pages.bat","",false);
                if(grant==0)MarkLargeGranted();
                else Append("提示：大页授权未完成（退出码 "+grant+"），可稍后在「工具」页手动启用，不影响启动。");
                privCacheAt=DateTime.MinValue;
            }

            Step("4/5 准备模型");
            if(!BackendPrepared()){
                string model=Box("Model").Text.Trim().Trim('"');
                if(model=="")throw new Exception("请先在「启动配置」选择包含原始 GGUF 分片的模型目录。");
                if(!Directory.Exists(model))throw new Exception("模型目录不存在："+model);
                string shard=FindRawShard(model);
                if(shard!=null){
                    Step("4/5 准备模型：分割、打包并生成 MTP（约需数分钟）");
                    string stage=FileAt(".setup");
                    if(Directory.Exists(stage))Directory.Delete(stage,true);
                    await Exec(Python(),"-I -X utf8 -u launch.py --prepare \""+shard+"\" \""+stage+"\"");
                    MovePrepared(stage);
                }else{
                    try{Detect(model);}catch(Exception){throw new Exception("模型目录中未找到原始第一片 GGUF（*-00001-of-*.gguf），也不是已准备的模型目录，请核对路径。");}
                    if(!BackendPrepared())throw new Exception("模型目录既不是已准备的模型，也没有原始第一片 GGUF，请核对路径。");
                }
            }
            if(BackendPrepared())Detect(root);

            Step("5/5 写入配置并校验");
            Save(false);
            await Exec(Python(),"-I -X utf8 launch.py --check");
            rocCacheAt=DateTime.MinValue;privCacheAt=DateTime.MinValue;
            RefreshSetupState();SelectPage(0);
            Message("一键配置完成。点击「启动服务」。");
        }catch(Exception e){
            Message("一键配置未完成："+e.Message);
            SelectPage(2);
        }finally{
            settingUp=false;Btn("Setup").IsEnabled=true;RefreshSetupState();State();
        }
    }
}
