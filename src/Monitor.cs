using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using Obj=System.Collections.Generic.Dictionary<string,object>;

partial class Manager {
    sealed class MetricCard {
        internal TextBlock Value,Detail;
        internal ProgressBar Bar;
    }
    sealed class Trend {
        internal Queue<double?> Samples=new Queue<double?>();
        internal TextBlock Caption;
        internal System.Windows.Shapes.Path Line;
        internal string Unit;
        internal double? Ceiling;
    }
    readonly Dictionary<string,MetricCard> metrics=new Dictionary<string,MetricCard>();
    readonly Dictionary<string,Trend> trends=new Dictionary<string,Trend>();
    static Obj Section(Obj source,string key){object value;return source.TryGetValue(key,out value)&&value is Obj?(Obj)value:new Obj();}
    static double? Metric(Obj source,string key){
        object value;double n;
        return source.TryGetValue(key,out value)&&value!=null&&!(value is bool)&&double.TryParse(Convert.ToString(value,CultureInfo.InvariantCulture),NumberStyles.Float,CultureInfo.InvariantCulture,out n)&&!double.IsNaN(n)&&!double.IsInfinity(n)&&n>=0?(double?)n:null;
    }
    static string F(double? value,string format="0.0"){return value.HasValue?value.Value.ToString(format,CultureInfo.InvariantCulture):"—";}
    static double? Ratio(double? n,double? d){return n.HasValue&&d>0?100*n/d:null;}
    static double? Speed(double? tokens,double? ms){return tokens.HasValue&&ms>0?tokens*1000/ms:null;}
    static double? Fresh(Obj totals){var input=Metric(totals,"prompt_tokens");var reused=Metric(totals,"reused");return input.HasValue&&reused.HasValue?Math.Max(0,input.Value-reused.Value):(double?)null;}
    static string Bytes(double? value){return F(value/1073741824)+" GiB";}
    TextBlock MonitorText(string text,bool hint=false){return new TextBlock{Text=text,TextWrapping=TextWrapping.Wrap,Style=(Style)w.Resources[hint?"hint":"heading"]};}
    Border MonitorBorder(UIElement child){return new Border{Style=(Style)w.Resources["card"],Margin=new Thickness(0,0,8,10),Padding=new Thickness(14),Child=child};}
    void AddMetric(string key,string title,bool bar=false){
        var panel=new StackPanel();panel.Children.Add(MonitorText(title,true));
        var card=new MetricCard{Value=new TextBlock{Text="—",FontSize=25,FontWeight=FontWeights.SemiBold,Margin=new Thickness(0,4,0,4)},Detail=MonitorText("等待服务数据",true)};
        card.Value.SetResourceReference(TextBlock.ForegroundProperty,"68EBC5");panel.Children.Add(card.Value);panel.Children.Add(card.Detail);
        if(bar){card.Bar=new ProgressBar{Minimum=0,Maximum=100,Height=4,Margin=new Thickness(0,10,0,0),BorderThickness=new Thickness(0)};card.Bar.SetResourceReference(Control.ForegroundProperty,"42E4BB");card.Bar.SetResourceReference(Control.BackgroundProperty,"283B4B");panel.Children.Add(card.Bar);}
        Get<Panel>("MonitorCards").Children.Add(MonitorBorder(panel));metrics[key]=card;
    }
    void AddTrend(string key,string title,string color,string unit,double? ceiling=null){
        var panel=new StackPanel();panel.Children.Add(MonitorText(title,true));
        var trend=new Trend{Unit=unit,Ceiling=ceiling,Caption=MonitorText("等待服务数据",true),Line=new System.Windows.Shapes.Path{StrokeThickness=2}};
        trend.Line.SetResourceReference(System.Windows.Shapes.Shape.StrokeProperty,color);
        var canvas=new Canvas{Width=300,Height=75,ClipToBounds=true};canvas.SetResourceReference(Panel.BackgroundProperty,"0B141D");canvas.Children.Add(trend.Line);
        panel.Children.Add(new Viewbox{Height=75,Stretch=Stretch.Fill,Margin=new Thickness(0,8,0,6),Child=canvas});panel.Children.Add(trend.Caption);
        Get<Panel>("MonitorCharts").Children.Add(MonitorBorder(panel));trends[key]=trend;
    }
    void MonitorControls(){
        AddMetric("decode","生成速度");AddMetric("prefill","预填充速度");AddMetric("ttft","首 token 延迟");
        AddMetric("reuse","输入 token 复用",true);AddMetric("context","逻辑上下文",true);AddMetric("draft","草稿接受率",true);
        AddMetric("cpu","CPU 使用率",true);AddMetric("ram","系统内存",true);AddMetric("vram","显存占用",true);
        AddTrend("decode","生成速度 · tok/s","44DFB1","tok/s");AddTrend("prefill","预填充速度 · tok/s","69D7F5","tok/s");
        AddTrend("cpu","CPU 使用率 · %","68EBC5","%",100);AddTrend("ram","系统内存 · GiB","95ACBF","GiB");
    }
    void SetMetric(string key,string value,string detail,double? percent=null){
        var card=metrics[key];card.Value.Text=value;card.Detail.Text=detail;
        if(card.Bar!=null){card.Bar.Value=Math.Max(0,Math.Min(100,percent??0));card.Bar.Opacity=percent.HasValue?1:0.25;}
    }
    void Plot(string key,double? value){
        var trend=trends[key];trend.Samples.Enqueue(value);if(trend.Samples.Count>60)trend.Samples.Dequeue();
        double upper=trend.Ceiling??Math.Max(1,trend.Samples.Where(x=>x.HasValue).Select(x=>x.Value).DefaultIfEmpty(0).Max()*1.1);
        var geometry=new StreamGeometry();bool pen=false;int i=60-trend.Samples.Count;
        using(var drawing=geometry.Open())foreach(var sample in trend.Samples){
            if(sample.HasValue){var point=new Point(i*300.0/59,73-Math.Min(upper,sample.Value)*70/upper);if(pen)drawing.LineTo(point,true,false);else drawing.BeginFigure(point,false,false);pen=true;}
            else pen=false;i++;
        }
        geometry.Freeze();trend.Line.Data=geometry;
        trend.Caption.Text="当前 "+F(value)+" "+trend.Unit+"    纵轴上限 "+F(upper)+" "+trend.Unit;
    }
    void ClearMonitor(){
        foreach(var pair in metrics)SetMetric(pair.Key,"—","等待服务数据");
        foreach(var trend in trends.Values){trend.Samples.Clear();trend.Line.Data=null;trend.Caption.Text="等待服务数据";}
        foreach(string name in new[]{"HardwareStats","CacheStats","TotalStats"})Text(name).Text="—";
        Text("MonitorState").Text="等待服务数据";Box("History").Clear();
    }
    void Render(Obj m){RenderMonitor(m,true);}
    void RenderMonitor(Obj m,bool windowsFallback){
        var live=Section(m,"live");var hw=new Obj(Section(m,"hardware"));var engine=Section(m,"engine");var totals=Section(m,"totals");var cache=Section(m,"conversation_cache");
        object rows;var requests=m.TryGetValue("requests",out rows)&&rows is IEnumerable?((IEnumerable)rows).Cast<object>().OfType<Obj>().ToArray():new Obj[0];
        var last=requests.FirstOrDefault()??new Obj();string state=V(live,"state");bool generating=state=="generating",reading=state=="reading",busy=generating||reading;
        bool fallback=false;
        if(!Metric(hw,"gpu_mem_used").HasValue&&windowsFallback){double bytes=VideoMemory();if(bytes>0){hw["gpu_mem_used"]=bytes;fallback=true;}}
        string scope=busy?"当前请求":"上一轮请求";
        Text("MonitorState").Text=scope+"  ·  "+(state=="idle"?"空闲，等待请求":reading?"正在预填充":generating?"正在生成":"等待服务数据")+"  ·  采样时间 "+DateTime.Now.ToString("HH:mm:ss");
        Text("Phase").Text=generating?"生成中  ·  "+V(live,"generated")+" tokens":reading?"预填充  ·  "+V(live,"prompt_read")+" / "+V(live,"prompt_total"):state=="idle"?"空闲，等待请求":"模型已卸载";
        var decode=busy?(generating?Metric(live,"tok_s"):null):Metric(last,"decode_tok_s");
        var prefill=busy?(reading?Metric(live,"prefill_tok_s_mean"):null):Speed(Metric(last,"prompt_read"),Metric(last,"prompt_ms"));
        var prompt=busy?(Metric(live,"prompt_tokens")??Metric(live,"prompt_total")):(Metric(last,"prompt_total")??Metric(last,"prompt_tokens"));
        var reused=Metric(busy?live:last,"reused");var output=Metric(busy?live:last,busy?"generated":"output_tokens");
        var capacity=Metric(engine,"max_context")??Metric(engine,"context");
        var context=prompt+output;var reuseRatio=Ratio(reused,prompt);var contextRatio=Ratio(context,capacity);
        Text("RateLabel").Text=generating?"实时生成 · tok/s":"上次生成均速 · tok/s";
        Text("Rate").Text=F(decode);
        Text("Summary").Text="排队请求    "+F(Metric(live,"queued"),"0")+"\n常驻 KV     "+F(Metric(engine,"kv_resident"),"N0")+"\n上下文        "+F(capacity,"N0")+"\n显存占用    "+Bytes(Metric(hw,"gpu_mem_used"))+"\n内存占用    "+Bytes(Metric(hw,"ram_used"))+"\n服务 PID    "+(server==null?"—":server.Id.ToString());
        SetMetric("decode",F(decode)+" tok/s",scope+" · 平均 "+F(busy?Metric(live,"tok_s_mean"):decode)+" tok/s");
        SetMetric("prefill",F(prefill)+" tok/s",busy?"已读取 "+F(Metric(live,"prompt_read"),"N0")+" / "+F(Metric(live,"prompt_total"),"N0")+" tokens":"耗时 "+F(Metric(last,"prompt_ms")/1000)+" s · 新读 "+F(Metric(last,"prompt_read"),"N0"));
        SetMetric("ttft",F(busy?null:Metric(last,"first_engine_token_s"),"0.000")+" s",busy?"当前请求尚无完成统计":"上一轮 · 不含排队");
        SetMetric("reuse",F(reuseRatio)+"%",F(reused,"N0")+" / "+F(prompt,"N0")+" tokens",reuseRatio);
        SetMetric("context",F(contextRatio)+"%",F(context,"N0")+" / "+F(capacity,"N0")+" tokens",contextRatio);
        var offered=busy?null:Metric(last,"drafts_offered");var accepted=busy?null:Metric(last,"drafts_accepted");
        SetMetric("draft",F(Ratio(accepted,offered))+"%",F(accepted,"N0")+" / "+F(offered,"N0")+" · 已接受 / 已提议",Ratio(accepted,offered));
        var cpu=Metric(hw,"cpu");var ram=Metric(hw,"ram_used");var ramTotal=Metric(hw,"ram_total");var vram=Metric(hw,"gpu_mem_used");var vramTotal=fallback?null:Metric(hw,"gpu_mem_total");
        SetMetric("cpu",F(cpu)+"%","整机使用率",cpu);
        SetMetric("ram",Bytes(ram),"总量 "+Bytes(ramTotal)+" · 使用率 "+F(Ratio(ram,ramTotal))+"%",Ratio(ram,ramTotal));
        SetMetric("vram",vram.HasValue?Bytes(vram):"—",fallback?"Windows 最大适配器专用占用":"总量 "+Bytes(vramTotal)+" · 使用率 "+F(Ratio(vram,vramTotal))+"%",Ratio(vram,vramTotal));
        Plot("decode",generating?Metric(live,"tok_s"):state=="idle"||reading?0:(double?)null);
        Plot("prefill",reading?Metric(live,"prefill_tok_s_mean"):state=="idle"||generating?0:(double?)null);
        Plot("cpu",cpu);Plot("ram",ram/1073741824);
        Text("HardwareStats").Text="GPU 利用率 "+F(Metric(hw,"gpu_util"))+"%    温度 "+F(Metric(hw,"gpu_temp"))+" °C    功耗 "+F(Metric(hw,"gpu_power"))+" W\n"+
            "可用 RAM "+Bytes(ramTotal.HasValue&&ram.HasValue?Math.Max(0,ramTotal.Value-ram.Value):(double?)null)+"    磁盘读取 "+F(Metric(hw,"disk_read_mb"))+" MiB/s    磁盘写入 "+F(Metric(hw,"disk_write_mb"))+" MiB/s\n"+
            "GPU 专家 "+F(Metric(engine,"expert_slots"),"N0")+" / "+F(Metric(engine,"experts"),"N0")+"    专家缓存 "+F(Metric(engine,"expert_cache_mib"))+" MiB\n"+
            "上一轮专家命中率 "+F(Metric(last,"hit_rate")*100)+"%    PCIe 专家占比 "+F(Metric(last,"pcie_share")*100)+"%\n"+
            "KV 格式 "+V(engine,"kv")+"    常驻 KV（配置） "+F(Metric(engine,"kv_resident"),"N0")+" tokens    上下文上限 "+F(capacity,"N0");
        Text("CacheStats").Text="会话停放 "+(cache.ContainsKey("enabled")?(Equals(cache["enabled"],true)?"开启":"关闭"):"—")+"    已用 "+F(Metric(cache,"bytes")/1048576)+" / "+F(Metric(cache,"budget_mib"))+" MiB\n"+
            "停放会话 "+F(Metric(cache,"parked"),"N0")+" / "+F(Metric(cache,"slots"),"N0")+"    保存 / 恢复 / 淘汰 "+F(Metric(cache,"parks"),"N0")+" / "+F(Metric(cache,"restores"),"N0")+" / "+F(Metric(cache,"evictions"),"N0")+"\n"+
            "发生输入复用的请求 "+F(Metric(cache,"requests_reused"),"N0")+" / "+F(Metric(cache,"requests"),"N0")+" · 非会话缓存命中率";
        Text("TotalStats").Text="本次服务累计 · 请求 "+F(Metric(totals,"requests"),"N0")+"    输入 "+F(Metric(totals,"prompt_tokens"),"N0")+"    复用 "+F(Metric(totals,"reused"),"N0")+"    输出 "+F(Metric(totals,"output_tokens"),"N0")+"\n"+
            "累计输入复用率 "+F(Ratio(Metric(totals,"reused"),Metric(totals,"prompt_tokens")))+"%    累计草稿接受率 "+F(Ratio(Metric(totals,"drafts_accepted"),Metric(totals,"drafts_offered")))+"%\n"+
            "加权预填充 "+F(Speed(Fresh(totals),Metric(totals,"prompt_ms")))+" tok/s    加权解码 "+F(Speed(Metric(totals,"output_tokens"),Metric(totals,"decode_ms")))+" tok/s";
        var sb=new StringBuilder("状态       输入      复用      输出      预填充    生成      TTFT(s)   接受率    耗时(s)\r\n");
        foreach(var r in requests)sb.AppendFormat("{0,-11}{1,-10}{2,-10}{3,-10}{4,-10}{5,-10}{6,-10}{7,-10}{8}\r\n",V(r,"finish"),F(Metric(r,"prompt_total")??Metric(r,"prompt_tokens"),"0"),F(Metric(r,"reused"),"0"),F(Metric(r,"output_tokens"),"0"),F(Speed(Metric(r,"prompt_read"),Metric(r,"prompt_ms"))),F(Metric(r,"decode_tok_s")),F(Metric(r,"first_engine_token_s"),"0.000"),F(Ratio(Metric(r,"drafts_accepted"),Metric(r,"drafts_offered")))+"%",F(Metric(r,"duration_s"),"0.000"));
        Box("History").Text=sb.ToString();
    }
}
