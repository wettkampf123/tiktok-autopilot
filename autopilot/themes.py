"""Themen: Wer tritt an? Jeder Eintrag: (Name, Kürzel, Emoji oder None, Farbe)."""

def _t(rows):
    return [dict(name=n, short=s, emoji=e, color=c) for n, s, e, c in rows]

THEMES = {
    "bundeslaender": dict(
        titel="Bundesländer", frage="Welches Bundesland {verb}?", dein="dein Bundesland",
        tags="#bundesland #deutschland #heimat",
        teams=_t([
            ("Baden-Württemberg", "BW", None, "#F2C200"), ("Bayern", "BY", None, "#1E88E5"),
            ("Berlin", "BE", None, "#E53935"), ("Brandenburg", "BB", None, "#B71C1C"),
            ("Bremen", "HB", None, "#EC407A"), ("Hamburg", "HH", None, "#3949AB"),
            ("Hessen", "HE", None, "#FF7043"), ("Mecklenburg-Vorpommern", "MV", None, "#00ACC1"),
            ("Niedersachsen", "NI", None, "#8D6E63"), ("Nordrhein-Westfalen", "NW", None, "#43A047"),
            ("Rheinland-Pfalz", "RP", None, "#8E24AA"), ("Saarland", "SL", None, "#5E35B1"),
            ("Sachsen", "SN", None, "#7CB342"), ("Sachsen-Anhalt", "ST", None, "#FB8C00"),
            ("Schleswig-Holstein", "SH", None, "#26A69A"), ("Thüringen", "TH", None, "#78909C")])),
    "sternzeichen": dict(
        titel="Sternzeichen", frage="Welches Sternzeichen {verb}?", dein="dein Sternzeichen",
        tags="#sternzeichen #horoskop #astrologie",
        teams=_t([
            ("Widder", "WID", "♈", "#E53935"), ("Stier", "STI", "♉", "#43A047"),
            ("Zwilling", "ZWI", "♊", "#FDD835"), ("Krebs", "KRE", "♋", "#90A4AE"),
            ("Löwe", "LÖW", "♌", "#FB8C00"), ("Jungfrau", "JUN", "♍", "#8D6E63"),
            ("Waage", "WAA", "♎", "#EC407A"), ("Skorpion", "SKO", "♏", "#8E24AA"),
            ("Schütze", "SCH", "♐", "#3949AB"), ("Steinbock", "STE", "♑", "#00897B"),
            ("Wassermann", "WAS", "♒", "#1E88E5"), ("Fisch", "FIS", "♓", "#26C6DA")])),
    "monate": dict(
        titel="Geburtsmonate", frage="Welcher Geburtsmonat {verb}?", dein="deinen Geburtsmonat",
        tags="#geburtsmonat #geburtstag",
        teams=_t([
            ("Januar", "JAN", None, "#42A5F5"), ("Februar", "FEB", None, "#7E57C2"),
            ("März", "MÄR", None, "#66BB6A"), ("April", "APR", None, "#EC407A"),
            ("Mai", "MAI", None, "#9CCC65"), ("Juni", "JUN", None, "#FFCA28"),
            ("Juli", "JUL", None, "#FF7043"), ("August", "AUG", None, "#EF5350"),
            ("September", "SEP", None, "#8D6E63"), ("Oktober", "OKT", None, "#F57C00"),
            ("November", "NOV", None, "#78909C"), ("Dezember", "DEZ", None, "#26A69A")])),
    "laender": dict(
        titel="Länder", frage="Welches Land {verb}?", dein="dein Land",
        tags="#länder #flaggen #europa",
        teams=_t([
            ("Deutschland", "DE", "🇩🇪", "#FFCE00"), ("Österreich", "AT", "🇦🇹", "#EF5350"),
            ("Schweiz", "CH", "🇨🇭", "#D50000"), ("Türkei", "TR", "🇹🇷", "#E53935"),
            ("Polen", "PL", "🇵🇱", "#F48FB1"), ("Italien", "IT", "🇮🇹", "#43A047"),
            ("Spanien", "ES", "🇪🇸", "#FFA000"), ("Frankreich", "FR", "🇫🇷", "#3949AB"),
            ("Kroatien", "HR", "🇭🇷", "#5C6BC0"), ("Griechenland", "GR", "🇬🇷", "#42A5F5"),
            ("Portugal", "PT", "🇵🇹", "#2E7D32"), ("Belgien", "BE", "🇧🇪", "#FF7043"),
            ("Albanien", "AL", "🇦🇱", "#B71C1C"), ("Serbien", "RS", "🇷🇸", "#8E24AA"),
            ("Dänemark", "DK", "🇩🇰", "#EC407A"), ("Rumänien", "RO", "🇷🇴", "#00ACC1")])),
    "buchstaben": dict(
        titel="Anfangsbuchstaben", frage="Welcher Anfangsbuchstabe {verb}?", dein="deinen Namen",
        tags="#namen #vornamen #buchstaben",
        teams=_t([(b, b, None, c) for b, c in zip("ABCDEFHJKLMNPRST", [
            "#E53935", "#1E88E5", "#43A047", "#FDD835", "#8E24AA", "#FB8C00", "#00ACC1", "#EC407A",
            "#7CB342", "#5E35B1", "#FF7043", "#26A69A", "#8D6E63", "#3949AB", "#78909C", "#C0CA33"])])),
    "essen": dict(
        titel="Lieblingsessen", frage="Welches Essen {verb}?", dein="dein Lieblingsessen",
        tags="#essen #foodtok #lieblingsessen",
        teams=_t([
            ("Pizza", "PIZ", "🍕", "#FB8C00"), ("Burger", "BUR", "🍔", "#8D6E63"),
            ("Popcorn", "POP", "🍿", "#FDD835"), ("Sushi", "SUS", "🍣", "#EC407A"),
            ("Döner", "DÖN", "🥙", "#7CB342"), ("Pasta", "PAS", "🍝", "#E53935"),
            ("Taco", "TAC", "🌮", "#FFCA28"), ("Eis", "EIS", "🍦", "#90CAF9"),
            ("Donut", "DON", "🍩", "#BA68C8"), ("Brezel", "BRE", "🥨", "#A1662F"),
            ("Schokolade", "SCO", "🍫", "#6D4C41"), ("Ramen", "RAM", "🍜", "#26A69A")])),
}

MODES = {
    "ring": dict(titel="Der Ring", verb="überlebt", regel="Wer rausfliegt, ist raus. Der Letzte gewinnt.",
                 tags="#simulation #battle #satisfying"),
    "rennen": dict(titel="Murmelrennen", verb="gewinnt das Rennen", regel="Wer zuerst unten ist, gewinnt.",
                   tags="#murmelrennen #marblerace #satisfying"),
    "gebiet": dict(titel="Gebietskampf", verb="erobert das Feld", regel="Nach einer Minute gewinnt die größte Fläche.",
                   tags="#simulation #eroberung #satisfying"),
}
PUNKTE = [10, 7, 5, 3, 2, 1]
