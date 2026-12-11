
## Агент для игры в Galaga (1981)

В этом репозитории находится gym окружение для аркадной версии игры Galaga (фактически, более сложной версии Space Invaders) + реализация обучения агента играть в неё.

Игра запускается внутри эмулятора аркадных машин FBNeo в составе библиотеки stable-retro и обертка для gym достает из оперативной памяти эмулятора изображение экрана (288x224x3) и очки/жизни. Для запуска нужен дамп с игрой; его можно взять на wowroms.

Пространство действий в игре следующее:

|Действие|Пояснение|
|:---|:---|
|NOOP|Ничего не делать|
|FIRE|Стрелять|
|RIGHT|Вправо|
|LEFT|Влево|
|RIGHTFIRE|Вправо + стрелять|
|LEFTFIRE|Влево + стрелять|

Архитектура нейронной сети агента схожа с Nature CNN, но с большим количеством сверток, чтобы работать с бОльшим полем экрана по сравнению с Atari 2600:

```
# Принимает на вход 4 кадра по 3 канала
nn.Conv2d(3*4, 32, kernel_size=8, stride=4),
nn.ReLU(),
nn.Conv2d(32, 64, kernel_size=4, stride=2),
nn.ReLU(),
nn.Conv2d(64, 64, kernel_size=4, stride=2),
nn.ReLU(),
nn.Conv2d(64, 64, kernel_size=3, stride=2),
nn.ReLU(),
nn.Flatten(),
# Далее следует такая голова ЛИБО две головы для dueling dqn
nn.Linear(2240, 512),
nn.ReLU(),
nn.Linear(512, 6),
```

В качестве награды за шаг используется дельта в очках, срезанная до 1 (нужно, т.к. дельта иногда может получиться очень большой.)

Установка зависимостей:

```
pip install gymnasium stable-retro opencv-python tensorboard
# + должен быть установлен какой-нибудь вариант torch
```

## Эксперименты

До общей отметки в ~3 млн шагов среды обучены четыре сети:

- Две с double dqn и сидами 1,2
- Две с double dqn + dueling dqn и сидами 1,2

Ниже представлены видео с геймплеем на лучшем из сидов.

|Double DQN|Double+Dueling DQN|
|:---|:---|
|<video src=https://github.com/user-attachments/assets/f6cf6285-7e26-4bc3-86ac-02b1ffc4a6a5 controls autoplay>|<video src=https://github.com/user-attachments/assets/1d061188-f6c0-452b-8fa4-c8ef8192e238 controls autoplay>|
