using System;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using Obj=System.Collections.Generic.Dictionary<string,object>;

class LocalizationTests {
    [STAThread] static int Main(string[] args){
        if(args.Length==3&&args[0]=="--backend-smoke"){
            try{Manager.TestBackendProcess(args[1],args[2]);Console.WriteLine("WPF backend lifecycle passed.");return 0;}
            catch(Exception e){Console.Error.WriteLine(e);return 1;}
        }
        try{Manager.TestLocalization(args.Length>0&&args[0]!="-"?args[0]:null,args.Length>1&&args[1]!="-"?args[1]:null,args.Length>2?args[2]:null);Console.WriteLine("Localization and monitor tests passed.");return 0;}
        catch(Exception e){Console.Error.WriteLine(e);return 1;}
    }
}
partial class Manager {
    internal static void TestBackendProcess(string backend,string config){
        var savedLocation=File.Exists(location)?File.ReadAllBytes(location):null;
        var app=new Application();var m=new Manager(false);
        System.Threading.SynchronizationContext.SetSynchronizationContext(new System.Windows.Threading.DispatcherSynchronizationContext(m.w.Dispatcher));
        var savedFiles=new System.Collections.Generic.Dictionary<string,byte[]>();
        foreach(var file in new[]{"manager.json","run.json","run.shared-settings.json","run.glimmer.json","run.glimmer.shared-settings.json"}){
            string path=Path.Combine(backend,file);savedFiles[path]=File.Exists(path)?File.ReadAllBytes(path):null;
        }
        try{
            m.timer.Stop();m.Load(backend);m.Apply(Read<System.Collections.Generic.Dictionary<string,string>>(config));
            var cfg=Read<System.Collections.Generic.Dictionary<string,string>>(config);m.Box("Model").Text=cfg["Model"];
            m.Launch(false);DateTime deadline=DateTime.Now.AddMinutes(15);
            while(!m.connected){
                if(m.server==null||m.server.HasExited)throw new Exception("Backend exited: "+m.console);
                if(DateTime.Now>deadline)throw new Exception("Backend readiness timed out: "+m.console);
                m.Tick();
                var frame=new System.Windows.Threading.DispatcherFrame();
                m.w.Dispatcher.BeginInvoke(System.Windows.Threading.DispatcherPriority.Background,new Action(()=>frame.Continue=false));
                System.Windows.Threading.Dispatcher.PushFrame(frame);
                System.Threading.Thread.Sleep(100);
            }
            string endpoint=m.endpoint;m.Stop();
            try{Http(endpoint+"/v1/models");throw new Exception("Listener survived Stop");}catch(System.Net.WebException){}
            m.Launch(true);deadline=DateTime.Now.AddSeconds(30);int checkCode=-1;
            while(m.server!=null){
                if(DateTime.Now>deadline)throw new Exception("Check timed out");
                if(m.server.HasExited)checkCode=m.server.ExitCode;
                m.Tick();
                var frame=new System.Windows.Threading.DispatcherFrame();
                m.w.Dispatcher.BeginInvoke(System.Windows.Threading.DispatcherPriority.Background,new Action(()=>frame.Continue=false));
                System.Windows.Threading.Dispatcher.PushFrame(frame);
                System.Threading.Thread.Sleep(100);
            }
            Assert(checkCode==0,"Post-stop configuration check failed");
        }finally{
            m.Stop();m.timer.Stop();m.tray.Dispose();m.quitting=true;m.w.Close();app.Shutdown();
            foreach(var item in savedFiles)if(item.Value==null){if(File.Exists(item.Key))File.Delete(item.Key);}else File.WriteAllBytes(item.Key,item.Value);
            if(savedLocation==null){if(File.Exists(location))File.Delete(location);}else File.WriteAllBytes(location,savedLocation);
        }
    }
    static void Assert(bool condition,string message){if(!condition)throw new Exception(message);}
    internal static void TestLocalization(string screenshot,string snapshot,string defaultSettings){
        var json=new System.Web.Script.Serialization.JavaScriptSerializer();
        Assert(ApiModelName(json.Deserialize<Obj>("{\"data\":[{\"id\":\"muse-glimmer\"}]}"))=="muse-glimmer","API alias from /v1/models");
        Assert(ApiModelName(json.Deserialize<Obj>("{\"data\":[]}"))=="—","Empty API index");
        var fast=ReadRun(new Obj{{"arch","muse-glimmer"},{"args",new object[]{"--prefill-chunk","512"}},
            {"env",new Obj{{"GLIMMER_KV_FLASH_FP32","1"},{"GLIMMER_IQ_REPACK","0"},{"GLIMMER_RDNA2_PREFILL","1"}}}});
        Assert(fast["GlimmerPrefill"]=="int8-512","Glimmer INT8 prefill import");
        var dot=ReadRun(new Obj{{"arch","muse-glimmer"},{"args",new object[]{"--prefill-chunk","1536"}},
            {"env",new Obj{{"GLIMMER_KV_FLASH_FP32","1"},{"GLIMMER_IQ_REPACK","0"},{"GLIMMER_RDNA2_PREFILL","1"},{"GLIMMER_PROMPT_DOT2","1"},{"GLIMMER_LONG_PREFILL_DUTY","40"}}}});
        Assert(dot["GlimmerPrefill"]=="dot2-1536","Glimmer dot2 prefill import");
        Assert(dot["GlimmerLongPrefillDuty"]=="40","Glimmer long prefill duty import");
        var small=ReadRun(new Obj{{"arch","muse-glimmer"},{"args",new object[]{"--prefill-chunk","512","--suffix","0"}},
            {"env",new Obj{{"GLIMMER_KV_FLASH_FP32","1"},{"GLIMMER_IQ_REPACK","0"},{"GLIMMER_RDNA2_PREFILL","1"},{"GLIMMER_PROMPT_DOT2","1"},{"GLIMMER_LONG_PREFILL_DUTY","auto"}}}});
        Assert(small["GlimmerPrefill"]=="dot2-512"&&small["GlimmerSuffix"]=="0"&&small["GlimmerLongPrefillDuty"]=="auto","Import 512 dot2 independently of INT8");
        var prom=ParsePrometheus("# comment\nllamacpp:tokens_predicted_total 42\nllamacpp:predicted_tokens_seconds 2.5e1\nllamacpp:prompt_tokens_seconds NaN\n");
        Assert(D(prom,"tokens_predicted_total")==42 && D(prom,"predicted_tokens_seconds")==25 && !prom.ContainsKey("prompt_tokens_seconds"),"llama.cpp metrics parsing");
        var rdna=ReadRun(new Obj{{"args",new object[]{"--kv","nvfp4"}},{"qwen4_mtp","draft"},{"qwen4_mtp_mode","on"},
            {"qwen4_mtp_spec",4},{"qwen4_mtp_min_p",0.35},{"env",new Obj{{"STRATA_GFX103_DEFAULTS","0"}}}});
        Assert(rdna["MtpOn"]=="开启" && rdna["MtpDir"]=="draft" && rdna["Spec"]=="4" && rdna["Threshold"]=="0.35" && rdna["Experimental"]=="关闭","RDNA2 0.1.96 config import");
        var df=ReadRun(new Obj{{"drafting","manual"},{"args",new object[]{"--spec","7","--spec-min-p","0.4","--draft","dflash2",
            "--draft-model",@"C:\中文模型\外置 1.pack","--draft-conf","0.28","--suffix-draft","0","--draft-fallback","none"}}});
        Assert(df["BackendKind"]=="strata"&&df["MtpOn"]=="DFlash2"&&df["QwenDraftWindow"]=="7"&&df["QwenDraftConf"]=="0.28","Qwen4 DFlash2 config import");
        Assert(df["QwenDraftPack"]==@"C:\中文模型\外置 1.pack"&&!df.ContainsKey("Spec")&&!df.ContainsKey("Threshold"),"DFlash2 settings must not overwrite MTP");
        Assert(ReadRun(new Obj{{"qwen4_mtp_mode","off"},{"args",new object[]{"--spec","2"}}})["MtpOn"]=="关闭","Plain Qwen4 import");
        var glimmerRun=ReadRun(new Obj{{"arch","muse-glimmer"},{"args",new object[]{"--model","Muse.gguf","--ctx","32768","--draft","draft.gguf","--mmproj","vision.gguf","--vision-mode","cpu"}},
            {"sampling",new Obj{{"temperature",0.5},{"seed",42}}},{"env",new Obj{{"STRATA_GLIMMER_PA_RDNA2","1"}}},{"effort","off"},{"port",9123}});
        Assert(glimmerRun["BackendKind"]=="strata-glimmer"&&glimmerRun["GlimmerDrafting"]=="dflash2"&&glimmerRun["GlimmerVision"]=="cpu"&&glimmerRun["GlimmerContext"]=="32768","Native Glimmer config import");
        Assert(glimmerRun["temperature"]=="0.5"&&glimmerRun["seed"]=="42"&&glimmerRun["Effort"]=="none"&&glimmerRun["Port"]=="9123"&&glimmerRun["GlimmerRdna2Attention"]=="1","Glimmer sampling/environment import");
        var llamaMuse=ReadRun(new Obj{{"backend_kind","llama.cpp"},{"arch","muse-glimmer"},{"model","Muse.gguf"},{"context",131072}});
        Assert(llamaMuse["BackendKind"]=="llama.cpp"&&llamaMuse["LlamaModel"]=="Muse.gguf"&&llamaMuse["LlamaContext"]=="131072","Explicit llama.cpp routing takes precedence over GGUF architecture");
        foreach(string culture in new[]{"zh-CN","zh-TW","zh-HK","zh-SG","zh"})Assert(I18n.Resolve("system",culture)=="zh-CN","Chinese detection: "+culture);
        foreach(string culture in new[]{"en-US","de-DE","ja-JP","fr-FR",""})Assert(I18n.Resolve("system",culture)=="en","English fallback: "+culture);
        Assert(I18n.Resolve("en","zh-CN")=="en","Manual English");
        Assert(I18n.Resolve("zh-CN","en-US")=="zh-CN","Manual Chinese");
        var app=new Application();var m=new Manager(false);
        try{
            Assert(m.root==""&&!((ComboBox)m.inputs["BackendKind"]).Items.Contains("strata-glimmer"),"No backend or add-on discovered during isolated UI tests");
            if(!string.IsNullOrEmpty(defaultSettings)){
                var packaged=Read<System.Collections.Generic.Dictionary<string,string>>(defaultSettings);
                Assert(packaged.Count==m.defaults.Count,"Packaged/UI settings count differs");
                foreach(var setting in m.defaults)Assert(packaged.ContainsKey(setting.Key)&&packaged[setting.Key]==setting.Value,"Packaged/UI default differs: "+setting.Key);
                Console.WriteLine("Checked {0} packaged settings against WPF defaults.",packaged.Count);
            }
            // Exercise a legacy config, not the user's currently saved LoRA preference.
            // Apply only changes the in-memory controls; never save this test fixture.
            m.Apply(new System.Collections.Generic.Dictionary<string,string>());
            var values=m.inputs.Keys.ToDictionary(k=>k,k=>m.Value(k));
            Assert(m.Value("LoraOn")=="关闭","Legacy configs must not enable LoRA");
            Assert(m.Value("MtpOn")=="开启"&&m.Value("Spec")=="3"&&m.Value("Threshold")=="0.5","Legacy Qwen4 keeps MTP");
            Assert(m.Value("QwenDraftPack")==""&&m.Value("QwenDraftWindow")=="6"&&m.Value("QwenDraftConf")=="0.35","External draft defaults");
            Assert(m.inputs["Threshold"].IsEnabled&&!m.inputs["QwenDraftPack"].IsEnabled,"MTP controls");
            m.Apply(df);
            Assert(!m.inputs["Spec"].IsEnabled&&!m.inputs["MtpDir"].IsEnabled&&!m.inputs["Proxy"].IsEnabled&&m.inputs["QwenDraftWindow"].IsEnabled&&m.inputs["QwenDraftPack"].IsEnabled,"External draft controls");
            string temp=Path.Combine(Path.GetTempPath(),"hybrid-detect-"+Guid.NewGuid().ToString("N"));
            try{
                Directory.CreateDirectory(Path.Combine(temp,"mtp-rt-blk40"));
                m.DetectMtp(temp);
                Assert(m.Value("MtpOn")=="DFlash2"&&m.Value("QwenDraftPack")==df["QwenDraftPack"],"Detect must preserve an explicit external draft");
            }finally{if(Directory.Exists(temp))Directory.Delete(temp,true);}
            m.SetValue("BackendKind","llama.cpp");
            Assert(m.Get<Border>("QwenDraftCard").Visibility==Visibility.Collapsed&&!m.inputs["QwenDraftPack"].IsEnabled,"Hide Qwen controls on llama.cpp");
            m.SetValue("BackendKind","strata");m.SetValue("MtpOn","关闭");
            Assert(!m.inputs["Spec"].IsEnabled&&!m.inputs["QwenDraftWindow"].IsEnabled&&!m.inputs["QwenDraftPack"].IsEnabled,"Plain Qwen4 disables both drafters");
            m.SetValue("MtpOn","开启");
            Assert(m.Value("Spec")=="3"&&m.Value("Threshold")=="0.5"&&m.Value("QwenDraftWindow")=="7"&&m.Value("QwenDraftPack")==df["QwenDraftPack"],"Independent drafts survive backend/mode switches");
            m.Apply(values);
            m.SetValue("LoraPath",@"C:\中文模型\测试 LoRA.gguf");m.SetValue("LoraScale","-0.5");
            string model=m.Box("Model").Text;
            m.SetValue("Vision","关闭");m.SetValue("CacheTail","开启");
            m.Box("Logs").Text="原始日志 C:\\中文模型\\开启.gguf";
            foreach(string language in new[]{"en","zh-CN","en"}){
                I18n.Language=language;m.RefreshLanguage();
                Assert(m.Value("Vision")=="关闭"&&m.Value("CacheTail")=="开启","Canonical values changed");
                Assert(m.Box("Model").Text==model,"Model path changed");
                Assert(m.Box("Logs").Text=="原始日志 C:\\中文模型\\开启.gguf","Raw logs changed");
                Assert((string)m.Btn("Start").Content==(language=="en"?"Start service":"启动服务"),"Static label did not switch");
                Assert((string)m.Btn("LoraInspect").Content==(language=="en"?"Inspect LoRA":"检查 LoRA"),"LoRA button translation");
                var choice=new ChoiceTranslation();
                Assert((string)choice.Convert("开启",typeof(string),"MtpOn",CultureInfo.InvariantCulture)=="MTP"&&m.Value("MtpOn")=="开启","MTP presentation and persisted value");
                Assert((string)choice.Convert("开启",typeof(string),"Vision",CultureInfo.InvariantCulture)==(language=="en"?"On":"开启"),"Other switches retain normal labels");
                Assert((string)m.Btn("ConvertQwenDraft").Content==(language=="en"?"Convert safetensors…":"转换 safetensors…"),"Qwen converter translation");
                Assert((string)m.Btn("GlimmerPreset").Content==(language=="en"?"Apply suffix preset":"应用后缀预测预设"),"Glimmer preset translation");
                Assert(m.Value("LoraPath")==@"C:\中文模型\测试 LoRA.gguf"&&m.Value("LoraScale")=="-0.5","LoRA path/scale changed during translation");
                m.Message("配置已保存。");
                Assert(m.Text("Message").Text==(language=="en"?"Config saved.":"配置已保存。"),"Dynamic status did not translate");
            }
            Assert(I18n.Translate("模型目录不存在：C:\\中文模型\\开启.gguf")=="Model folder does not exist: C:\\中文模型\\开启.gguf","Diagnostic path was translated");
            m.Apply(values);
            var imported=ReadRun(new Obj{{"args",new object[]{"--pack","cached-pack","--native","base.gguf","--native-dense-gguf","cached-dense.gguf"}},
                {"strata_hybrid_lora",new Obj{{"path","adapter.gguf"},{"scale","-0.5"},{"source_pack","original-pack"},{"source_native","original-base.gguf"},{"source_tokenizer","original-tokenizer"}}}});
            Assert(imported["Pack"]=="original-pack"&&imported["Native"]=="original-base.gguf"&&imported["Tokenizer"]=="original-tokenizer"&&imported["LoraScale"]=="-0.5"&&imported["LoraOn"]=="开启","Engine-config import must restore sources, not double-merge cached weights");
            foreach(var p in values)Assert(m.Value(p.Key)==p.Value,"Unsaved setting changed: "+p.Key);
            m.SetValue("BackendKind","llama.cpp");m.UpdateBackendUi();
            Assert(m.Get<Border>("LlamaCard").Visibility==Visibility.Visible&&m.Get<Border>("LoraCard").Visibility==Visibility.Collapsed,"llama.cpp backend cards");
            Assert(m.Text("QwenSetupHint").Visibility==Visibility.Collapsed&&m.Get<DockPanel>("ModelFolder").Visibility==Visibility.Visible,"llama.cpp folder fallback without Qwen preparation");
            Assert(!((FrameworkElement)m.inputs["KV"].Parent).IsEnabled&&!m.Btn("Fast").IsEnabled,"Strata-only controls must be disabled for llama.cpp");
            Assert(m.Value("KV")==values["KV"]&&m.Value("Context")==values["Context"],"Switching backends changed Strata settings");
            Assert(m.Value("LlamaGlimmerEmbedding")=="auto","Embedding placement must be opt-in");
            m.SetValue("LlamaGlimmerEmbedding","ROCm0");
            m.SetValue("LlamaSpecType","draft-dflash2");m.SetValue("LlamaVision","cpu");
            m.SetValue("LlamaDraftModel",@"C:\中文模型\draft.gguf");
            m.SetBackendChoices(false);
            Assert(!((ComboBox)m.inputs["BackendKind"]).Items.Contains("strata-glimmer"),"Base package hides missing add-on");
            m.SetValue("BackendKind","llama.cpp");
            bool rejected=false;
            try{m.ApplyImported(glimmerRun);}catch(Exception e){rejected=e.Message==MissingGlimmer;}
            Assert(rejected&&m.Value("BackendKind")=="llama.cpp","Missing add-on must not silently import as Qwen");
            m.SetBackendChoices(true);
            m.SetValue("BackendKind","strata-glimmer");m.UpdateBackendUi();
            m.SetValue("GlimmerModel",@"C:\中文模型\Muse-Glimmer.gguf");m.UpdateModel();
            Assert((string)m.Text("ModelTitle").ToolTip==m.Value("GlimmerModel")&&m.Text("Summary").Text.Contains("Muse-Glimmer"),"Glimmer tooltip and summary must match selected GGUF");
            Assert(m.Get<Border>("GlimmerCard").Visibility==Visibility.Visible&&m.Get<Border>("LlamaCard").Visibility==Visibility.Collapsed&&m.Get<Border>("LoraCard").Visibility==Visibility.Collapsed,"Independent Glimmer card");
            Assert(m.Text("QwenSetupHint").Visibility==Visibility.Collapsed&&m.Get<DockPanel>("ModelFolder").Visibility==Visibility.Collapsed,"Native Glimmer accepts a GGUF file directly");
            Assert(!((FrameworkElement)m.inputs["RdnaPreset"].Parent).IsEnabled&&!m.Btn("Fast").IsEnabled,"Glimmer must not apply Qwen presets");
            Assert(m.Value("GlimmerDrafting")=="off"&&m.Value("GlimmerVision")=="off","Glimmer sidecars opt in");
            Assert(!m.inputs["GlimmerLongPrefillDuty"].IsEnabled&&m.Value("GlimmerLongPrefillDuty")=="30","Only dot2 uses the long prompt duty cycle");
            m.SetValue("GlimmerPrefill","dot2-1536");
            Assert(m.inputs["GlimmerLongPrefillDuty"].IsEnabled&&!m.inputs["GlimmerRdna2Attention"].IsEnabled,"Independent legacy and dot2 options");
            m.SetValue("GlimmerLongPrefillDuty","auto");m.SetValue("GlimmerSlotCache","2048");
            Assert(m.Value("GlimmerLongPrefillDuty")=="auto"&&m.Value("GlimmerSlotCache")=="2048","Adaptive pacing and text cache are selectable");
            m.SetValue("GlimmerSlotCache","0");
            m.SetValue("GlimmerLongPrefillDuty","50");m.SetValue("GlimmerPrefill","int8-512");
            Assert(!m.inputs["GlimmerLongPrefillDuty"].IsEnabled&&m.Value("GlimmerLongPrefillDuty")=="50","Keep inactive duty choice");
            m.SetValue("GlimmerDrafting","dflash2");m.SetValue("GlimmerDraftModel","old.gguf");
            m.SetValue("GlimmerSuffix","0");m.SetValue("GlimmerCpuFfn","4");m.SetValue("GlimmerContext","32768");
            m.ApplyGlimmerPreset();
            Assert(m.Value("GlimmerPrefill")=="dot2-1536"&&m.Value("GlimmerKV")=="q8_0"&&m.Value("GlimmerSwaKV")=="q8_0","Suffix preset dual KV");
            Assert(m.Value("GlimmerContext")=="32768"&&m.Value("GlimmerLongPrefillDuty")=="30"&&m.Value("GlimmerCpuFfn")=="auto","Keep valid context, use conservative pacing");
            Assert(m.Value("GlimmerDrafting")=="off"&&m.Value("GlimmerSuffix")=="auto"&&m.Value("GlimmerDraftModel")=="old.gguf"&&!m.inputs["GlimmerDraftModel"].IsEnabled,"Disable draft without losing its path");
            m.SetValue("GlimmerLongPrefillDuty","auto");m.SetValue("GlimmerContext","262144");m.ApplyGlimmerPreset();
            Assert(m.Value("GlimmerContext")=="131072"&&m.Value("GlimmerLongPrefillDuty")=="auto","Cap context and preserve adaptive pacing");
            m.SetValue("GlimmerPrefill","dot2-512");
            Assert(m.inputs["GlimmerLongPrefillDuty"].IsEnabled&&!m.inputs["GlimmerDrafting"].IsEnabled,"Small dot2 chunk also supports pacing and requires no draft");
            m.SetValue("GlimmerPrefill","int8-512");
            m.SetValue("GlimmerVision","cpu");m.SetValue("GlimmerDrafting","dflash2");
            m.SetValue("BackendKind","llama.cpp");m.UpdateBackendUi();
            Assert(m.Value("LlamaSpecType")=="draft-dflash2"&&m.Value("LlamaVision")=="cpu"&&m.Value("LlamaDraftModel")==@"C:\中文模型\draft.gguf","Backend switches preserve independent settings");
            Assert(m.Value("LlamaGlimmerEmbedding")=="ROCm0","Preserve the llama.cpp embedding choice");
            m.RenderLlama(new Obj{{"tokens_predicted_total",42},{"prompt_tokens_total",100},{"predicted_tokens_seconds",25},{"requests_processing",0}});
            Assert(m.Text("TotalStats").Text.Contains("42")&&m.metrics["ttft"].Value.Text=="—","llama.cpp monitor must not fabricate Strata metrics");
            m.SetValue("BackendKind","strata");m.UpdateBackendUi();
            Assert(m.Get<Border>("LlamaCard").Visibility==Visibility.Collapsed&&m.Get<Border>("LoraCard").Visibility==Visibility.Visible,"Strata backend cards restored");
            Assert(m.Text("QwenSetupHint").Visibility==Visibility.Visible&&m.Get<DockPanel>("ModelFolder").Visibility==Visibility.Visible,"Restore Qwen model setup");
            m.Apply(values);
            m.TestMonitor();
            m.SelectPage(1);
            Assert(m.Get<Border>("ServiceSidebar").Visibility==Visibility.Collapsed,"Monitor should use the full window width");
            Assert(m.Get<Grid>("Pages").Margin.Right==24,"Monitor content should keep balanced outer margins");
            m.SelectPage(0);
            Assert(m.Get<Border>("ServiceSidebar").Visibility==Visibility.Visible,"Sidebar should remain on non-monitor pages");
            if(!string.IsNullOrEmpty(snapshot)){
                var actual=Read<Obj>(snapshot);m.ClearMonitor();m.RenderMonitor(actual,false);
                Assert(m.metrics["reuse"].Value.Text!="—%","Real snapshot must populate request statistics");
                Assert(m.Box("History").Text.Contains("stop"),"Real history rows");
                Assert(m.Text("TotalStats").Text.Contains("Service totals"),"Real cumulative metrics");
            }
            foreach(var item in m.displayTranslations){
                // Check every live static/dynamic UI label, except the intentionally bilingual language label.
                var field=typeof(DisplayTranslation).GetField("rendered",System.Reflection.BindingFlags.Instance|System.Reflection.BindingFlags.NonPublic);
                string label=field.GetValue(item) as string;
                Assert(label==null||label=="Language / 语言"||!Regex.IsMatch(label,@"[\u4e00-\u9fff]"),"Untranslated label: "+label);
            }
            if(!string.IsNullOrEmpty(screenshot)){
                m.SelectPage(1);
                m.w.Show();m.w.UpdateLayout();
                CaptureMonitor(m,screenshot);
                m.Get<ScrollViewer>("MonitorScroll").ScrollToBottom();m.w.UpdateLayout();CaptureMonitor(m,screenshot+".details.png");
                I18n.Language="zh-CN";m.RefreshLanguage();m.SetTheme(false);m.Get<ScrollViewer>("MonitorScroll").ScrollToTop();m.w.UpdateLayout();CaptureMonitor(m,screenshot+".zh-CN.png");
                m.SelectPage(0);I18n.Language="en";m.RefreshLanguage();((ScrollViewer)m.Get<Grid>("Pages").Children[0]).ScrollToVerticalOffset(320);m.w.UpdateLayout();CaptureMonitor(m,screenshot+".lora-en.png");
                I18n.Language="zh-CN";m.RefreshLanguage();m.w.UpdateLayout();CaptureMonitor(m,screenshot+".lora-zh.png");
            }
        }finally{m.timer.Stop();m.tray.Dispose();m.quitting=true;m.w.Close();app.Shutdown();}
    }
    static void CaptureMonitor(Manager m,string path){
        var image=new RenderTargetBitmap((int)m.w.ActualWidth,(int)m.w.ActualHeight,96,96,PixelFormats.Pbgra32);
        image.Render(m.w);var encoder=new PngBitmapEncoder();encoder.Frames.Add(BitmapFrame.Create(image));
        using(var f=File.Create(path))encoder.Save(f);
    }
    void TestMonitor(){
        var last=new Obj{{"prompt_total",1000},{"reused",750},{"output_tokens",20},{"prompt_read",250},{"prompt_ms",100},{"decode_ms",400},{"decode_tok_s",50},{"first_engine_token_s",0.123},{"drafts_accepted",3},{"drafts_offered",4},{"duration_s",0.5},{"finish","stop"},{"hit_rate",0.8},{"pcie_share",0.1}};
        var snapshot=new Obj{
            {"engine",new Obj{{"max_context",2000},{"kv_resident",1024},{"kv","nvfp4"},{"expert_slots",6000},{"experts",10240},{"expert_cache_mib",6400}}},
            {"live",new Obj{{"state","idle"},{"queued",0}}},
            {"requests",new object[]{last}},
            {"hardware",new Obj{{"cpu",0},{"ram_used",8589934592d},{"ram_total",17179869184d},{"disk_read_mb",1.2},{"disk_write_mb",0.1}}},
            {"totals",new Obj{{"requests",2},{"prompt_tokens",1500},{"reused",1000},{"output_tokens",30},{"prompt_ms",100},{"decode_ms",600},{"drafts_accepted",3},{"drafts_offered",4}}},
            {"conversation_cache",new Obj{{"enabled",false},{"budget_mib",0},{"bytes",0},{"slots",0},{"parked",0},{"parks",0},{"restores",0},{"evictions",0},{"requests",2},{"requests_reused",1}}}
        };
        ClearMonitor();RenderMonitor(snapshot,false);
        Assert(metrics["prefill"].Value.Text=="2500.0 tok/s","Prefill must use fresh tokens, not all input");
        Assert(metrics["reuse"].Value.Text=="75.0%","Input reuse ratio");
        Assert(metrics["context"].Value.Text=="51.0%","Logical context includes output");
        Assert(metrics["ttft"].Value.Text=="0.123 s","TTFT units");
        Assert(metrics["draft"].Value.Text=="75.0%","Draft acceptance");
        Assert(metrics["cpu"].Value.Text=="0.0%","Zero CPU is a valid reading");
        Assert(metrics["vram"].Value.Text=="—","Missing VRAM is not zero");
        Assert(trends["decode"].Samples.Last()==0,"Idle speed plotted as zero");
        Assert(Text("TotalStats").Text.Contains("5000.0 tok/s")&&Text("TotalStats").Text.Contains("50.0 tok/s"),"Weighted totals");
        Assert(Text("HardwareStats").Text.Contains("— °C"),"Missing GPU sensor value");
        Assert(Text("CacheStats").Text.Contains("Off"),"Disabled parking remains distinct from prefix reuse");
        var live=Section(snapshot,"live");
        live["state"]="reading";live["prompt_tokens"]=1800;live["prompt_total"]=1800;live["prompt_read"]=200;live["reused"]=1200;live["prefill_tok_s_mean"]=800;live["generated"]=0;
        RenderMonitor(snapshot,false);
        Assert(metrics["prefill"].Value.Text=="800.0 tok/s","Live prefill");
        Assert(metrics["ttft"].Value.Text=="— s"&&metrics["draft"].Value.Text=="—%","Active request must not borrow old request statistics");
        live["state"]="generating";live["tok_s"]=42;live["tok_s_mean"]=40;
        RenderMonitor(snapshot,false);Assert(metrics["decode"].Value.Text=="42.0 tok/s","Live decode");
        for(int i=0;i<65;i++)RenderMonitor(new Obj(),false);
        Assert(trends.Values.All(t=>t.Samples.Count==60),"Bounded 60-sample charts");
        Assert(metrics["reuse"].Value.Text=="—%","Missing metric/zero denominator");
        Assert(trends["cpu"].Samples.Last()==null,"Missing samples leave gaps");
        Assert(!Metric(new Obj{{"n",double.NaN}},"n").HasValue&&!Metric(new Obj{{"n",double.PositiveInfinity}},"n").HasValue,"Nonfinite metrics rejected");
        ClearMonitor();Assert(trends.Values.All(t=>t.Samples.Count==0),"New launch clears trends");
        live["state"]="idle";
        for(int i=0;i<20;i++)RenderMonitor(snapshot,false);
        I18n.Language="zh-CN";RefreshLanguage();Assert(metrics["decode"].Detail.Text.Contains("上一轮"),"Dynamic metric switches to Chinese");
        I18n.Language="en";RefreshLanguage();Assert(metrics["decode"].Detail.Text.Contains("Last request"),"Dynamic metric switches back to English");
    }
}
