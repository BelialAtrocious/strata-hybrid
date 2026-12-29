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
    void UpdateBackendUi(){
        if(!inputs.ContainsKey("LlamaModel")||!inputs.ContainsKey("PythonExe"))return;
        Get<Border>("LlamaCard").Visibility=IsLlama?Visibility.Visible:Visibility.Collapsed;
        Get<Border>("LoraCard").Visibility=IsLlama?Visibility.Collapsed:Visibility.Visible;
        foreach(string key in flags.Concat(new[]{"Context","Resident","KV","Spec","Threshold","Vision","Threads","R","DR","MinB","Pin","Keep","Prefill","Cache","Slots","PromptCache","CacheEvery","CacheTail","CacheSpread","PleIo","LargePages","PleOn","MtpOn","DenseSame","ImageTokens","Pack","Native","Ple","Profile","MtpDir","Tokenizer","Projector","Reader","Deterministic","RdnaPreset"}))
            if(inputs.ContainsKey(key))((FrameworkElement)inputs[key].Parent).IsEnabled=!IsLlama;
        Text("BackendHint").Text=IsLlama
            ?I18n.Translate("llama.cpp 直接读取原始 GGUF，无需 Pack。Strata 专用设置不生效；API 模型名为 strata-hybrid。")
            :I18n.Translate("Strata 用于 QWEN4 MoE；保留 NVFP4、PLE、MTP 与混合专家支持。");
        Btn("Fast").IsEnabled=Btn("Strict").IsEnabled=Btn("Neutral").IsEnabled=!IsLlama;
        if(!IsLlama&&Value("RdnaPreset")!="auto")foreach(string key in flags.Concat(new[]{"R","DR","MinB"}))((FrameworkElement)inputs[key].Parent).IsEnabled=false;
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
        Text("Summary").Text="llama.cpp · HIP 7.2 / CPU\nAPI model: strata-hybrid\nPID: "+(server==null?"—":server.Id.ToString());
        Text("HardwareStats").Text="llama.cpp · b13791\n"+I18n.Translate("未采集的指标显示 —，不使用 Strata 的统计口径。");
        Text("CacheStats").Text="llama.cpp · "+I18n.Translate("原生缓存；Strata 停放与检查点设置不适用。");
        Text("TotalStats").Text="Prompt: "+F(prompt,"N0")+" tokens    Output: "+F(predicted,"N0")+" tokens";
        Box("History").Text=I18n.Translate("请求明细请查看 llama.cpp 日志或 API 响应中的 timings。");
    }
}
