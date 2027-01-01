using System;
using System.Collections;
using System.Collections.Generic;
using System.ComponentModel;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.RegularExpressions;
using System.Web.Script.Serialization;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Data;
using System.Windows.Markup;

// Presentation only: never translate settings values, model paths, or engine logs.
static class I18n {
    internal static readonly string PreferencePath=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"strata-hybrid","language.txt");
    internal static string Mode=ReadMode();
    internal static string Language=Resolve(Mode,CultureInfo.CurrentUICulture.Name);
    internal static readonly Dictionary<string,string> English=Load();
    static readonly Regex phrases=new Regex(string.Join("|",English.Keys.OrderByDescending(k=>k.Length).Select(Regex.Escape)),RegexOptions.Compiled);
    static readonly Regex paths=new Regex(@"(?:[A-Za-z]:[\\/]|\\\\)[^\r\n]*");
    static string ReadMode(){try{string s=File.ReadAllText(PreferencePath).Trim();return s=="zh-CN"||s=="en"?s:"system";}catch(IOException){return "system";}catch(UnauthorizedAccessException){return "system";}}
    static Dictionary<string,string> Load(){using(var stream=Assembly.GetExecutingAssembly().GetManifestResourceStream("english"))using(var r=new StreamReader(stream))return new JavaScriptSerializer().Deserialize<Dictionary<string,string>>(r.ReadToEnd());}
    internal static string Resolve(string mode,string culture){return mode=="zh-CN"?"zh-CN":mode=="en"?"en":culture.Equals("zh",StringComparison.OrdinalIgnoreCase)||culture.StartsWith("zh-",StringComparison.OrdinalIgnoreCase)?"zh-CN":"en";}
    internal static string Translate(string source){
        if(Language=="zh-CN"||string.IsNullOrEmpty(source))return source;
        // Preserve filenames in diagnostic messages as well as all editable path controls.
        var result=new System.Text.StringBuilder();int offset=0;
        foreach(Match p in paths.Matches(source)){
            result.Append(phrases.Replace(source.Substring(offset,p.Index-offset),m=>English[m.Value]));
            result.Append(p.Value);offset=p.Index+p.Length;
        }
        result.Append(phrases.Replace(source.Substring(offset),m=>English[m.Value]));return result.ToString();
    }
}

sealed class ChoiceTranslation : IValueConverter {
    public object Convert(object value,Type target,object parameter,CultureInfo culture){
        if((string)parameter=="MtpOn"&&value as string=="开启")return "MTP";
        return I18n.Translate(value as string)??value;
    }
    public object ConvertBack(object value,Type target,object parameter,CultureInfo culture){throw new NotSupportedException();}
}

partial class Manager {
    // Keep the original source for every display property. Changing language does not
    // recreate the window, reset unsaved fields, or restart an in-flight engine/tool.
    sealed class DisplayTranslation {
        readonly DependencyObject target;
        readonly DependencyProperty property;
        readonly DependencyPropertyDescriptor descriptor;
        string source,rendered;
        bool updating;
        internal DisplayTranslation(DependencyObject obj,DependencyProperty dp){
            target=obj;property=dp;source=obj.GetValue(dp) as string;
            descriptor=DependencyPropertyDescriptor.FromProperty(dp,obj.GetType());
            descriptor.AddValueChanged(obj,Changed);Refresh();
        }
        void Changed(object sender,EventArgs e){
            if(updating)return;
            string current=target.GetValue(property) as string;
            if(current!=rendered){source=current;Refresh();}
        }
        internal void Refresh(){
            rendered=I18n.Translate(source);updating=true;
            try{target.SetCurrentValue(property,rendered);}finally{updating=false;}
        }
        internal void Dispose(){descriptor.RemoveValueChanged(target,Changed);}
    }
    readonly List<DisplayTranslation> displayTranslations=new List<DisplayTranslation>();
    readonly List<ComboBox> localizedChoices=new List<ComboBox>();
    readonly Dictionary<System.Windows.Forms.ToolStripItem,string> trayLabels=new Dictionary<System.Windows.Forms.ToolStripItem,string>();
    void Track(DependencyObject target,DependencyProperty property){if(target.GetValue(property) is string)displayTranslations.Add(new DisplayTranslation(target,property));}
    void TrackTree(DependencyObject node){
        var text=node as TextBlock;
        // These contain user-supplied names/paths; their descriptive statuses are refreshed below.
        if(text!=null&&text.Name!="ModelTitle"&&text.Name!="Quant"&&text.Name!="ModelFile"&&text.Name!="Url")Track(text,TextBlock.TextProperty);
        if(node is Button)Track(node,ContentControl.ContentProperty);
        if(node is FrameworkElement){Track(node,FrameworkElement.ToolTipProperty);Track(node,AutomationProperties.NameProperty);}
        var combo=node as ComboBox;
        if(combo!=null){localizedChoices.Add(combo);return;}
        foreach(object child in LogicalTreeHelper.GetChildren(node))if(child is DependencyObject)TrackTree((DependencyObject)child);
    }
    void InitLanguage(){
        var picker=Get<ComboBox>("Language");
        var modes=new[]{"system","zh-CN","en"};
        picker.ItemsSource=new[]{"自动检测系统语言","简体中文","English"};
        picker.SelectedIndex=Math.Max(0,Array.IndexOf(modes,I18n.Mode));
        TrackTree(w);Track(Box("History"),TextBox.TextProperty);
        foreach(System.Windows.Forms.ToolStripItem item in tray.ContextMenuStrip.Items)trayLabels[item]=item.Text;
        RefreshLanguage();
        picker.SelectionChanged+=(s,e)=>Guard(()=>{
            if(picker.SelectedIndex<0)return;
            string mode=modes[picker.SelectedIndex];
            Write(I18n.PreferencePath,mode);
            I18n.Mode=mode;I18n.Language=I18n.Resolve(mode,CultureInfo.CurrentUICulture.Name);
            RefreshLanguage();
        });
        w.Closed+=(s,e)=>{foreach(var item in displayTranslations)item.Dispose();};
    }
    void RefreshLanguage(){
        w.Language=XmlLanguage.GetLanguage(I18n.Language);
        foreach(var item in displayTranslations)item.Refresh();
        foreach(var pair in trayLabels)pair.Key.Text=I18n.Translate(pair.Value);
        foreach(var combo in localizedChoices){
            var label=new FrameworkElementFactory(typeof(TextBlock));
            label.SetBinding(TextBlock.TextProperty,new Binding{Converter=new ChoiceTranslation(),ConverterParameter=combo.Name});
            combo.ItemTemplate=new DataTemplate{VisualTree=label};
        }
        UpdateModel();
    }
}
