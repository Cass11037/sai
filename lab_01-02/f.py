from pyswip import Prolog

RACES_DICT = {
    "эльф": "elf",
    "эльфы": "elf",
    "человек": "human",
    "люди": "human",
    "полуэльф": "half_elf",
    "полуэльфы": "half_elf",
    "тифлинг": "tiefling",
    "тифлинги": "tiefling",
    "дроу": "drow",
    "темный эльф": "dark_elf",
    "темные эльфы": "dark_elf",
    "лесной эльф": "wood_elf",
    "лесные эльфы": "wood_elf",
    "гитьянки": "githyanki",
}

CLASSES_DICT = {
    "вор": "rogue",
    "плут": "rogue",
    "убийца": "rogue",
    "рога": "rogue",
    "волшебник": "wizard",
    "маг": "wizard",
    "жрец": "cleric",
    "хил": "cleric",
    "клирик": "cleric",
    "колдун": "warlock",
    "чернокнижник": "warlock",
    "друид": "druid",
    "варвар": "barbarian",
    "паладин": "paladin",
    "воин": "fighter",
    "боец": "fighter",
    "следопыт": "ranger",
    "рейнджер": "ranger",
    "монах": "monk",
    "чародей": "sorcerer",
    "бард": "bard",
}


# Приветствуем юзера
def greet_user():
    print("Привет! Как тебя зовут?")
    name = input()
    print(f"Приятно познакомиться, {name}!\n")
    print("Я помогу тебе подобрать напарника/напарников для отряда в BG3.")
    return name


# Функция для парсинга и нормализации ввода пользователя
def parse_and_normalize_input(user_input):
    user_input = user_input.lower().replace(",", "").replace("рассы:", "расы:")

    if "расы:" not in user_input or "классы:" not in user_input:
        raise ValueError("Формат строки не совпадает с шаблоном.")

    right_part = user_input.split("расы:")[1]
    parts = right_part.split("и классы:")
    raw_races = parts[0].split()
    raw_classes = parts[1].split()

    normalized_races = []
    normalized_classes = []

    for r in raw_races:
        if r in RACES_DICT:
            normalized_races.append(RACES_DICT[r])
        else:
            print(f"[!] Неизвестная раса '{r}'. Я пропущу её.")

    for c in raw_classes:
        if c in CLASSES_DICT:
            normalized_classes.append(CLASSES_DICT[c])
        else:
            print(f"[!] Неизвестный класс '{c}'. Я пропущу его.")

    return normalized_races, normalized_classes


# Спрашиваем у юзера о расах и классах персонажей
def ask_about_characters():
    print(
        "Напиши в формате 'Мне нравятся расы: <раса1>, <раса2> и классы: <класс1>, <класс2>'"
    )
    print(
        "Имеющиеся расы: эльф, человек, полуэльф, тифлинг, дроу, темный эльф, лесной эльф, гитьянки."
    )
    print(
        "Имеющиеся классы: вор, волшебник, жрец, колдун, друид, варвар, паладин, воин, следопыт, монах, чародей, бард."
    )

    user_input = input("Твой запрос: ")
    race_list, class_list = parse_and_normalize_input(user_input)

    return race_list, class_list


# Спрашиваем у юзера о характеристиках персонажей
def ask_about_characteristics():
    print("\nДолжен ли персонаж считаться сильным? (да/нет)")
    return input().lower() == "да"


# Спрашиваем у юзера о ночном зрении персонажей
def ask_about_night_vision():
    print("Должен ли персонаж иметь ночное зрение? (да/нет)")
    return input().lower() == "да"


# Функция для создания множества из списка словарей
def make_set(list_of_dicts):
    return set([d["X"] for d in list_of_dicts])


# Ранжирование персонажей
def ranging_characters(
    characters,
    race_list,
    class_list,
    strong_characters,
    nv_characters,
    is_strong,
    has_night_vision,
):
    scores = {}
    explanation = {}
    for character in characters:
        score = 0
        reasons = []

        if character in race_list:
            score += 2
            reasons.append("подходит по расе")
        if character in class_list:
            score += 2
            reasons.append("подходит по классу")
        if is_strong and character in strong_characters:
            score += 1
            reasons.append("сильный персонаж")
        if has_night_vision and character in nv_characters:
            score += 1
            reasons.append("имеет ночное зрение")
        if score > 1:
            scores[character] = score
            explanation[character] = reasons
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return ranked, explanation


# Функция для получения рекомендаций на основе введенных пользователем данных
def get_recommendations(race_list, class_list, is_strong, has_night_vision):
    all_characters_res = list(prolog.query("character(X)"))
    all_characters = make_set(all_characters_res)

    race_characters = set()
    for race in race_list:
        clean_race = race.replace("-", "_")
        res = list(prolog.query(f"has_race(X, {clean_race})"))
        race_characters.update(make_set(res))

    class_characters = set()
    for char_class in class_list:
        res = list(prolog.query(f"has_class(X, {char_class})"))
        class_characters.update(make_set(res))

    strong_characters = (
        make_set(list(prolog.query("is_strong(X)"))) if is_strong else set()
    )

    nv_characters = (
        make_set(list(prolog.query("has_night_vision(X)")))
        if has_night_vision
        else set()
    )
    return ranging_characters(
        all_characters,
        race_characters,
        class_characters,
        strong_characters,
        nv_characters,
        is_strong,
        has_night_vision,
    )


# Проверка конфликтов
def check_conflicts(top_candidates):
    conflicts = []
    names = [candidate[0] for candidate in top_candidates]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            res = list(prolog.query(f"is_in_conflict_with({names[i]}, {names[j]})"))
            if res:
                conflicts.append((names[i], names[j]))
    return conflicts


# ------------------------------------------- Основная логика программы -------------------------------------------
prolog = Prolog()
prolog.consult("games.pl")
name = greet_user()

while True:

    try:
        race_list, class_list = ask_about_characters()

        is_strong = False
        has_night_vision = False

        ranked_candidates, explanations = get_recommendations(
            race_list, class_list, is_strong, has_night_vision
        )

        if len(ranked_candidates) > 3:
            print(
                f"\n{len(ranked_candidates)} кандидатов найдено. Я могу показать только Топ-3. Давай добавим дополнительные критерии, чтобы лучше отранжировать персонажей."
            )
            is_strong = ask_about_characteristics()
            has_night_vision = ask_about_night_vision()

            ranked_candidates, explanations = get_recommendations(
                race_list, class_list, is_strong, has_night_vision
            )
        if not ranked_candidates:
            print(
                "К сожалению, я не смог найти персонажей, которые подходят хотя бы по одному критерию."
            )
        else:
            # Вывод Топ-3 кандидатов
            top_3 = ranked_candidates[:3]
            for idx, (character, score) in enumerate(top_3, 1):
                reasons_text = ", ".join(explanations[character])
                print(f"{idx}. {character.capitalize()} (Рейтинг совпадения: {score})")
                print(f"   Почему: {reasons_text}.")
                print("-" * 40)
            if len(top_3) > 1:
                party_conflicts = check_conflicts(top_3)
                if party_conflicts:
                    print("\n[!] ВНИМАНИЕ: Персонажи в отряде могут конфликтовать:")
                    for char1, char2 in party_conflicts:
                        print(
                            f" - {char1.capitalize()} и {char2.capitalize()} ненавидят друг друга. Это может привести к проблемам в отряде."
                        )

    except ValueError as e:
        print(f"Ошибка! {e}")
    except Exception as e:
        print(f"Произошла непредвиденная ошибка: {e}")
