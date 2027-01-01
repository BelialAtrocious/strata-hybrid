using System;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net;
using System.Text.RegularExpressions;
using System.Windows;
using System.Windows.Controls;
using Obj=System.Collections.Generic.Dictionary<string,object>;

partial class Manager {
    bool IsLlama {get{return inputs.ContainsKey("BackendKind")&&Value("BackendKind")=="llama.cpp";}}
    bool IsGlimmer {get{return inputs.ContainsKey("BackendKind")&&Value("BackendKind")=="strata-glimmer";}}
    bool IsQwen {get{return !IsLlama&&!IsGlimmer;}}
    string BackendTitle {get{return IsLlama?"llama.cpp":IsGlimmer?"strata-glimmer":"Strata / QWEN4";}}
    void DirectEngineControls(){
        group="LlamaOptions";
        Field("LlamaContext","llama.cpp 上下文","8192");Field("LlamaThreads","CPU 线程","6");
        Field("LlamaGpuLayers","GPU 层数 · auto / all / N","auto");
        Field("LlamaKV","llama.cpp KV","f16","f32","f16","bf16","f8_e4m3","q8_0","q4_0","q4_1","iq4_nl","q5_0","q5_1");
        Toggle("LlamaMoeCache","MoE 自动缓存");Field("LlamaFlash","Flash Attention","auto","auto","on","off");
        Field("LlamaBatch","Batch tokens","2048");Field("LlamaUbatch","Microbatch tokens","512");Field("LlamaParallel","Parallel slots","1");
        Field("LlamaVision","视觉设备","off","off","cpu","gpu");Field("LlamaImageTokens","图像 token 上限","1024");
        Field("LlamaGlimmerEmbedding","Glimmer 输入嵌入","auto","auto","ROCm0");
        group="LlamaSpecOptions";
        Field("LlamaSpecType","投机解码","none","none","draft-mtp","draft-simple","draft-eagle3","draft-dflash","draft-dflash2","draft-dspark","draft-lilicorr","ngram-simple","ngram-map-k","ngram-map-k4v","ngram-mod","ngram-cache");
        Field("LlamaDraftMax","草稿最大 tokens","3");Field("LlamaDraftMin","草稿最小 tokens","0");
        Field("LlamaDraftGpuLayers","草稿 GPU 层数","auto");Field("LlamaDraftThreads","草稿 CPU 线程","6");
        Field("LlamaDraftPMin","草稿最低概率","0");Field("LlamaDraftSampling","草稿采样","greedy","greedy","probabilistic");
        group=null;
        AddPath("LlamaModel","原始 GGUF · 第一片","LlamaPaths");AddPath("LlamaProjector","视觉 mmproj","LlamaPaths");AddPath("LlamaDraftModel","草稿 GGUF","LlamaSpecPaths");
        ((TextBox)inputs["LlamaModel"]).TextChanged+=(s,e)=>UpdateModel();
        group="GlimmerOptions";
        Field("GlimmerContext","Glimmer 上下文","8192");Field("GlimmerKV","Glimmer KV","auto","auto","fp16","q8_0","q5_0","q4_0","q4_1","nvfp4");
        Field("GlimmerSwaKV","滑窗 KV","auto","auto","fp16","q8_0");
        Field("GlimmerDrafting","Glimmer 投机解码","off","off","dflash2");Field("GlimmerDraftK","DFlash2 草稿长度","7","4","7","8","15");
        Field("GlimmerSuffix","后缀预测","auto","auto","0","1");Field("GlimmerHostSelector","CPU 草稿选择器","auto","auto","0","1");
        Field("GlimmerCpuFfn","CPU FFN 分组 · auto / N","auto");Field("GlimmerVision","Glimmer 视觉设备","off","off","auto","cpu","gpu");
        Field("GlimmerSlotCache","Glimmer 会话缓存 MiB","0");Field("GlimmerRdna2Attention","旧版 dot2 解码 · 已停用","0","0");
        inputs["GlimmerRdna2Attention"].IsEnabled=false;
        Field("GlimmerPrefill","预填充 · 双 q8 / ≤128K","standard","standard","fp32-512","int8-512","dot2-512","dot2-1536");
        Field("GlimmerLongPrefillDuty","长提示占空比 % · dot2","30","30","40","50","60","75","100","auto");
        Bind("GlimmerPreset",ApplyGlimmerPreset);
        group=null;
        AddPath("GlimmerModel","Muse-Glimmer GGUF","GlimmerPaths");AddPath("GlimmerDraftModel","Glimmer DFlash2 GGUF","GlimmerPaths");AddPath("GlimmerProjector","Glimmer mmproj","GlimmerPaths");
        ((TextBox)inputs["GlimmerModel"]).TextChanged+=(s,e)=>UpdateModel();
        foreach(string key in new[]{"GlimmerPrefill","GlimmerDrafting","GlimmerVision"})
            ((ComboBox)inputs[key]).SelectionChanged+=(s,e)=>UpdateGlimmerUi();
    }
    bool GlimmerDot2 {get{return Value("GlimmerPrefill")=="dot2-1536"||Value("GlimmerPrefill")=="dot2-512";}}
    void UpdateGlimmerUi(){
        inputs["GlimmerLongPrefillDuty"].IsEnabled=GlimmerDot2;
        bool draft=Value("GlimmerDrafting")=="dflash2";
        // Leave a conflicting imported setting editable so it can be turned off.
        inputs["GlimmerDrafting"].IsEnabled=!GlimmerDot2||draft;
        inputs["GlimmerDraftK"].IsEnabled=inputs["GlimmerHostSelector"].IsEnabled=draft&&!GlimmerDot2;
        ((FrameworkElement)inputs["GlimmerDraftModel"].Parent).IsEnabled=draft&&!GlimmerDot2;
        ((FrameworkElement)inputs["GlimmerProjector"].Parent).IsEnabled=Value("GlimmerVision")!="off";
    }
    void ApplyGlimmerPreset(){
        int context;
        if(!int.TryParse(Value("GlimmerContext"),NumberStyles.None,CultureInfo.InvariantCulture,out context)||context<4096)
            SetValue("GlimmerContext",defaults["GlimmerContext"]);
        else if(context>131072)SetValue("GlimmerContext","131072");
        SetValue("GlimmerKV","q8_0");SetValue("GlimmerSwaKV","q8_0");
        SetValue("GlimmerDrafting","off");SetValue("GlimmerSuffix","auto");SetValue("GlimmerCpuFfn","auto");
        if(Value("GlimmerLongPrefillDuty")!="auto")SetValue("GlimmerLongPrefillDuty","30");
        SetValue("GlimmerPrefill","dot2-1536");
        Message("已应用后缀预测预设。请核对上下文和长提示占空比，再检查配置。");
    }
    void UpdateDraftUi(){
        bool mtp=IsQwen&&Value("MtpOn")=="开启",external=IsQwen&&Value("MtpOn")=="DFlash2";
        var card=Get<Border>("QwenDraftCard");
        card.Visibility=IsQwen?Visibility.Visible:Visibility.Collapsed;
        card.IsEnabled=IsQwen;
        foreach(string key in new[]{"Spec","Threshold","QwenDraftWindow","QwenDraftConf"}){
            bool show=key.StartsWith("QwenDraft")?external:mtp;
            var field=(FrameworkElement)inputs[key].Parent;
            field.Visibility=show?Visibility.Visible:Visibility.Collapsed;
            field.IsEnabled=show;
        }
        Text("MtpHint").Visibility=mtp?Visibility.Visible:Visibility.Collapsed;
        var panel=Get<StackPanel>("QwenPackPanel");
        panel.Visibility=external?Visibility.Visible:Visibility.Collapsed;
        panel.IsEnabled=external;
        bool active=mtp&&Value("Spec")!="0";
        inputs["Threshold"].IsEnabled=active;
        ((FrameworkElement)inputs["MtpDir"].Parent).IsEnabled=active;
        ((FrameworkElement)inputs["Proxy"].Parent).IsEnabled=active&&Value("RdnaPreset")=="auto";
    }
    void UpdateBackendUi(){
        if(!inputs.ContainsKey("LlamaModel")||!inputs.ContainsKey("PythonExe"))return;
        Get<Border>("LlamaCard").Visibility=IsLlama?Visibility.Visible:Visibility.Collapsed;
        Get<Border>("GlimmerCard").Visibility=IsGlimmer?Visibility.Visible:Visibility.Collapsed;
        Get<Border>("LoraCard").Visibility=IsQwen?Visibility.Visible:Visibility.Collapsed;
        Text("QwenSetupHint").Visibility=IsQwen?Visibility.Visible:Visibility.Collapsed;
        // llama.cpp can still use the folder when no explicit GGUF is selected.
        Get<DockPanel>("ModelFolder").Visibility=IsGlimmer?Visibility.Collapsed:Visibility.Visible;
        foreach(string key in flags.Concat(new[]{"Context","Resident","KV","Vision","Threads","R","DR","MinB","Pin","Keep","Prefill","Cache","Slots","PromptCache","CacheEvery","CacheTail","CacheSpread","PleIo","LargePages","PleOn","DenseSame","ImageTokens","Pack","Native","Ple","Profile","Tokenizer","Projector","Reader","Deterministic","RdnaPreset"}))
            if(inputs.ContainsKey(key))((FrameworkElement)inputs[key].Parent).IsEnabled=IsQwen;
        Text("BackendHint").Text=IsLlama
            ?"llama.cpp 直接读取原始 GGUF，无需 Pack。API 模型名见 /v1/models。"
            :IsGlimmer?"原生 Muse-Glimmer：后缀预测默认 auto，无需草稿模型。两种 dot2 档均需关闭草稿。"
            :"Strata 用于 Qwen4 MoE。默认使用 MTP，也可单独选择外置 DFlash2。";
        Btn("Fast").IsEnabled=Btn("Strict").IsEnabled=Btn("Neutral").IsEnabled=IsQwen;
        if(IsQwen&&Value("RdnaPreset")!="auto")foreach(string key in flags.Concat(new[]{"R","DR","MinB"}))((FrameworkElement)inputs[key].Parent).IsEnabled=false;
        UpdateDraftUi();UpdateGlimmerUi();
    }
    void RenderGlimmer(Obj m){
        Render(m);
        Text("HardwareStats").Text="strata-glimmer · HIP 7.2\n"+I18n.Translate("独立的稠密模型引擎；QWEN4 专家缓存和 rocBLAS 标定不适用。")+"\n"+I18n.Translate("未采集")+" = —";
    }
    static string HttpText(string url){
        var req=(HttpWebRequest)WebRequest.Create(url);req.Proxy=null;req.Timeout=1800;req.ReadWriteTimeout=1800;
        using(var response=req.GetResponse())using(var reader=new StreamReader(response.GetResponseStream()))return reader.ReadToEnd();
    }
    internal static Obj ParsePrometheus(string text){
        var result=new Obj();
        foreach(string line in text.Split('\n')){
            var match=Regex.Match(line,@"^llamacpp:([a-zA-Z0-9_]+)(?:\{[^}]*\})?\s+([-+0-9.eE]+)\s*$");
            double value;if(match.Success&&double.TryParse(match.Groups[2].Value,NumberStyles.Float,CultureInfo.InvariantCulture,out value)&&!double.IsInfinity(value)&&!double.IsNaN(value))result[match.Groups[1].Value]=value;
        }
        return result;
    }
    static Obj LlamaMetrics(string url){
        Http(url+"/health");
        return ParsePrometheus(HttpText(url+"/metrics"));
    }
    string llamaAlias="—";
    internal static string ApiModelName(Obj index){
        object data;
        var models=index.TryGetValue("data",out data)?data as System.Collections.IList:null;
        var first=models!=null&&models.Count>0?models[0] as Obj:null;
        return first!=null&&first.ContainsKey("id")?V(first,"id"):"—";
    }
    void RenderLlama(Obj m){
        double? predicted=Metric(m,"tokens_predicted_total"),prompt=Metric(m,"prompt_tokens_total");
        double? decode=Metric(m,"predicted_tokens_seconds"),prefill=Metric(m,"prompt_tokens_seconds");
        var processing=Metric(m,"requests_processing");bool busy=processing>0;
        Text("MonitorState").Text="llama.cpp · "+(busy?I18n.Translate("正在生成"):I18n.Translate("空闲，等待请求"))+" · "+DateTime.Now.ToString("HH:mm:ss");
        Text("Phase").Text=busy?I18n.Translate("正在生成"):I18n.Translate("空闲，等待请求");
        Text("RateLabel").Text="llama.cpp · tok/s";Text("Rate").Text=F(decode);
        SetMetric("decode",F(decode)+" tok/s","llama.cpp /metrics");
        SetMetric("prefill",F(prefill)+" tok/s","llama.cpp /metrics");
        foreach(string key in new[]{"ttft","reuse","context","draft","cpu","ram"})SetMetric(key,"—",I18n.Translate("未采集"));
        double vram=VideoMemory();SetMetric("vram",vram>0?Bytes(vram):"—","Windows GPU");
        Plot("decode",busy?decode:0);Plot("prefill",busy?prefill:0);Plot("cpu",null);Plot("ram",null);
        Text("Summary").Text="llama.cpp · HIP 7.2 / CPU\nAPI model: "+llamaAlias+"\nPID: "+(server==null?"—":server.Id.ToString());
        Text("HardwareStats").Text="llama.cpp · b13791\n"+I18n.Translate("未采集的指标显示 —，不使用 Strata 的统计口径。");
        Text("CacheStats").Text="llama.cpp · "+I18n.Translate("原生缓存；Strata 停放与检查点设置不适用。");
        Text("TotalStats").Text="Prompt: "+F(prompt,"N0")+" tokens    Output: "+F(predicted,"N0")+" tokens";
        Box("History").Text=I18n.Translate("请求明细请查看 llama.cpp 日志或 API 响应中的 timings。");
    }
}
