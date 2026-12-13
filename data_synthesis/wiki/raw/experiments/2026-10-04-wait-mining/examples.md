# Consensus-only waits: random examples (seed 42)

Each chunk is 960 ms. `·` = nothing written. At each disagreement READ: the cause and the competing candidate tokens (oracle = the token the true continuation prefers).

## AUD0000000117_82 chunks 12..14 (disagreement 3, word-align wrote in 2, resolved by future_sampling)

source: For whom years are centuries and centuries millennia? But I mustn't let these fantasies run away with me! Enough of these fairy tales that time has changed for me into harsh realities. I repeat opinion had crystallized as to the nature of this phenomenon, And the public accepted without argument the existence of a prodigious creature that had nothing in common with the fabled sea serpent. Yet if some saw it purely as a scientific problem to be solved,

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| 10 | has changed for me into harsh | · | 已将它们变成了残酷 | split_after_one_token: 对我来说 / 在我 / 对我 / 已经 / 在 / 般 (oracle 在我) |
| 11 | realities.  | 童话在我眼中已因时间而化为严酷的现实。 | 的现实。 |  |
| **12** | I | · | 我 | split_first_token: 我 / 我想 / 我希望 / 关于 / 我去 / 我在 / 我决定 / 我开始 (oracle 我) |
| **13** | repeat opinion | · | 重复 | too_few_futures:  (oracle None) |
| **14** | had crystallized | · | · | split_first_token: 我 / 我在 / 在 / 我的 / 投票 / 会议 / 到 / 经过 (oracle 我) |
| 15 | as to the nature of | 我重申， | 一下，关于 |  |

## AUD0000000025_201 chunks 6..10 (disagreement 5, word-align wrote in 5, resolved by future_sampling)

source: And he was always going to, and he never did and he died intestate, as you know. And at that, of course, Sir Gilbert Carstairs came forward, and a moment, Interrupted Mr. Lindsey. Did anybody know where he was at the time of his father's death? Nobody hereabouts, at any rate, Replied Mr. Portlethorpe.

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| 4 | died intestate, | 付诸行动，最终 | ， |  |
| 5 | as you know.  | 他未留遗嘱便去世了，正如你所知。 | 正如你所知，他去世时没有立遗嘱。 |  |
| **6** | And at | · | 而且 | split_first_token: 而 / 而在 / 而且 / 到了 / 并且 / 夜晚 / 庆祝活动 / 那场 (oracle 此时) |
| **7** | that, of course, | · | ，当然地， | split_first_token: 至此 / 对此 / 因此 / 而 / 此时 / 说到 / 为此 / 听到 (oracle 此时) |
| **8** | Sir Gilbert | · | 吉尔伯特 | split_first_token: 对此 / 说到 / 因此 / 此时 / 听到 / 至于 / 说到这里 / 至此 (oracle 此时) |
| **9** | Carstairs came | · | ·卡斯蒂尔斯爵士走上 | split_first_token: 此时 / 至此 / 就在这时 / 因此 / 对此 / 就 / 为此 / 这时 (oracle 此时) |
| **10** | forward, and | · | 前来， | split_first_token: 此时 / 至此 / 于是 / 对此 / 在此 / 在那 (oracle 此时) |
| 11 | a moment,  | 此时，吉尔伯特·卡斯特斯爵士挺身而出， | 片刻之后， |  |

## POD0000006138_6 chunks 19..28 (disagreement 9, word-align wrote in 3, resolved by final_chunk)

source: When a computer system is under lots of load that system needs to distribute that load so that no single component gets overwhelmed with the traffic, with the load that results from a traffic, And this is called load balancing. What are the different parts of an application that need to be scaled or need to have load distributed across them,

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| 17 | load | · | 负载 | split_after_one_token: ， / 。 (oracle 。) |
| 18 | balancing.  | 负载均衡。 | 均衡。 |  |
| **19** | What | · | · | split_first_token: 您 / 你 / 现在 / 你在 / 您在 / 你还 / 你能 / 告诉我 (oracle 应用程序) |
| **20** | are the different | · | · | split_first_token: 在 / 解决 / 有哪些 / 市场上 / 投资 / 研究人员 / 研究者 / 现有 (oracle 应用程序) |
| **21** | parts of | · | · | split_first_token: 在现代 / 现代 / 不同 / 词 / 标准 / 内燃 / 人体 / 人类 (oracle 应用程序) |
| **22** | an | · | · | split_first_token: 用于 / 传统 / 句子 / 段落 / 一段 / 引擎 / 发动机 / 发动机的 (oracle 应用程序) |
| **23** | application that | · | 应用程序的哪些不同部分 | split_first_token: 应用程序 / 在 / 根据 / 完成 / 开发人员 / 开发者 / 那么 / 非 (oracle 应用程序) |
| **24** | need to be | · | 需要 | split_first_token: 应用程序 / 在 / 提交 / 处理 / 部署 / 为确保 / 需要 / 为了 (oracle 应用程序) |
| **25** |  | · | · | silence |
| **26** | scaled or need to | · | 扩展，或者需要 | split_first_token: 应用程序 / 在 / 根据 / 那么 (oracle 应用程序) |
| **27** | have load | · | · | split_first_token: 应用程序 / 在 / 在高 (oracle 应用程序) |
| **28** | distributed | · | · | split_first_token: 在 / 应用程序 / 在高 / 当 / 随着 / 根据 (oracle 应用程序) |
| 29 | across them,  | 应用程序中哪些不同部分需要扩展或需要在其间分配负载， | 在它们之间分配负载？ |  |

## POD0000002498_8 chunks 0..6 (disagreement 7, word-align wrote in 5, resolved by future_sampling)

source: He was pretty late in taking the space, So the space that we wound up with was actually a triangle. And the hypotenuse of the triangle was the glazed curtain wall looking at Columbus Circle,

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| **0** | He | · | 他 | split_first_token: 他 / 他对 / 过去 / 他在 / 在过去的 / 他是 (oracle 他) |
| **1** | was pretty | · | · | split_first_token: 他 / 他对 / 他在 / 由于 / 就 / 他和 / 他总是 / 连续 (oracle 他) |
| **2** | late | · | · | split_first_token: 他 / 由于 / 他把 / 与 / 在 / 他以 / 他在 / 他对 (oracle 他) |
| **3** | in taking the | · | 去占 | split_after_one_token: 坐 / 迟迟 / 赶 / 直到 / 洗澡 / 为了 / 错过了 / 错过 (oracle 花) |
| **4** | space,  | · | 位置的时候已经相当晚了。 | split_first_token: 他 / 他在 / 尽管 / 虽然他 / 虽然 / 在 / 在其他 / 由于 (oracle 他) |
| **5** | So the space that | · | 所以 | split_after_one_token: 花 / 占 / 迟迟 / 占用 / 来得 / 入住 (oracle 花) |
| **6** | we wound up with | · | 我们最终得到的空间 | split_after_one_token: 花 / 占 / 搬 / 来得 / 占用 / 迟迟 (oracle 花) |
| 7 | was actually a | 他花了不少时间才 | 实际上是一个 |  |

## POD0000000631_31 chunks 7..12 (disagreement 4, word-align wrote in 3, resolved by future_sampling)

source: Nine women in your family have had mastectomies and seven have died, including your mother, your grandmother. You have been immersed in this history of open-air nuclear testing that came downwind where you grew up in southern UTAH. I have to imagine that in all of that you've you've known what it is to be really angry

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| 5 | your mother, your | 你的母亲 | 你的母亲和 |  |
| 6 | grandmother.  | 和祖母。 | 祖母。 |  |
| **7** |  | · | · | silence |
| **8** | You have | · | 你一直 | split_first_token: 你 / 你有 / 如果你 / 你现在 / 你需要 / 你在 / 你的 / 你必须 (oracle 你) |
| **9** | been immersed in | · | 生活在 | split_first_token: 你 / 你对 / 在过去 / 过去一年 / 过去 / 你还 (oracle 你) |
| **10** | this | · | 这段 | split_first_token: 你 / 在过去的 / 在过去 / 过去 / 自 / 自从 / 从 / 在你 (oracle 你) |
| **11** | history of | · | · | split_first_token: 你 / 在过去的 / 在过去 / 自 / 自从 / 你还 (oracle 你) |
| **12** |  | · | · | silence |
| 13 | open-air nuclear | 你一直沉浸 | 露天 |  |

## AUD0000000166_90 chunks 21..23 (disagreement 3, word-align wrote in 2, resolved by future_sampling)

source: And was commanded never more to appear in his presence. Temple bowed his heart was too full to permit him to speak he left the house precipitately, And hastened to relate the cause of his sorrows to his good old friend and his amiable daughter. In the mean time, the Earl, vexed to the soul that such a fortune should be lost, Determined to offer himself a candidate for Miss Weatherby's favour.

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| 19 | In the | · | · | split_first_token: 在 / 清晨 / 傍晚 / 暮 / 晨光 / 夜幕 / 夜色 / 外面 (oracle 与此同时) |
| 20 | mean time, the | 与此同时， | 与此同时， |  |
| **21** | Earl, vexed | · | 伯爵 | split_after_one_token: 因 / 被 / 对 / 怒 / 气得 / 愤怒 / 恼 / 气 (oracle 因) |
| **22** | to the soul that | · | · | split_after_one_token: 因 / 内心 / 心中 / 对 / 被 (oracle 因) |
| **23** | such a fortune | · | 因如此大的财富 | split_after_one_token: 内心 / 因 / 心中 / 被 (oracle 因) |
| 24 | should be lost,  | 伯爵因失去这样一笔财富而恼怒至极， | 竟会丧失而怒火中烧，心烦意乱。 |  |

## AUD0000000113_146 chunks 25..27 (disagreement 3, word-align wrote in 2, resolved by final_chunk)

source: often they did not hear when they were spoken to they often did not understand when they heard they answered confusedly or at random sally sold molasses by weight, sugar by the yard, and furnished soap when asked for candles, And Aleck put the cat in the wash and fed milk to the soiled linen. Everybody was stunned and amazed, and went about muttering, What can be the matter with the fosters?

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| 23 | stunned and amazed, | · | 人都惊呆了，感到惊奇， | split_first_token: 所有人都 / 大家都 / 每个人都 / 所有人 / 当 / 大家 / 尽管 (oracle 所有人都) |
| 24 | and went about | 所有人都惊呆了， | 开始 |  |
| **25** | muttering, What | · | 低声嘀咕起来。 | split_first_token: 震惊 / 难以置信 / 一边 / 感到 (oracle 震惊) |
| **26** | can be the | · | · | split_first_token: 感到 / 震惊 / 一边 (oracle 感到) |
| **27** | matter with the | · | 这些 | split_first_token: 感到 / 震惊 / 难以置信 / 一边 (oracle 感到) |
| 28 | fosters?  | 一边四处走动，一边喃喃自语：“福斯特家到底出了什么事？” | 养子到底怎么了？ |  |

## YOU0000015661_8 chunks 7..13 (disagreement 7, word-align wrote in 3, resolved by source_sentence_end)

source: The one that really makes my heart race is still the love sculpture. The Robert Indiana Love Sculpture, to have the iconic work of one of the most famous pop artists in the world is really pretty special. I love the tony tasset mood sculpture.

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| 5 | Love | 罗伯特·印第安纳的 | 爱 |  |
| 6 | Sculpture, to | 《爱》雕塑， | 之雕塑，能够 |  |
| **7** | have the | · | 拥有 | too_few_futures:  (oracle None) |
| **8** | iconic work | · | · | split_first_token: 为了 / 让 / 这件 / 为了让 / 作为 / 竟 / 竟然 / 由于 (oracle 拥有) |
| **9** | of one of the | · | · | split_first_token: 作为 / 这位 / 这件 / 拥有 / 这座 / 为了 / 要 / 能够 (oracle 拥有) |
| **10** | most famous | · | · | too_few_futures:  (oracle None) |
| **11** | pop artists | · | · | split_first_token: 作为 / 这位 / 这件 / 这一 / 竟然 / 拥有 / 能够 / 能 (oracle 拥有) |
| **12** | in the world | · | 这位世界上最著名的流行艺术家的标志性作品 | split_first_token: 作为 / 这位 / 这件 / 将 / 因其 / 之所以 / 这一 / 拥有 (oracle 拥有) |
| **13** | is really pretty | · | ，真的非常 | split_first_token: 作为 / 拥有 / 能够 / 要 / 要了解 / 若要 / 在 / 据 (oracle 拥有) |
| 14 | special.  | 拥有这位世界上最著名的波普艺术家之一的标志性作品，确实非常特别。 | 特别。 |  |

## AUD0000000094_172 chunks 5..7 (disagreement 3, word-align wrote in 3, resolved by future_sampling)

source: Her eyes moistened as she read his grateful, affectionate words, And she thanked God that her old, lonely life had still power to send a ray of golden light into other lives. But a few days later Tom came to her, and said in his simple, honest way, Aunt Jane, Your note has puffed me up so, that I almost wish you had not written it. She smiled a little, then she said we have all read of the wand of a certain king that turned to pure gold every object it touched.

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| 3 | affectionate words,  | 他那充满感激与深情的话语时，眼眶湿润了 | 深情的话语时，眼睛湿润了。 |  |
| 4 | And she thanked God | ，她感谢上帝 | 她感谢上帝 |  |
| **5** | that her old, | · | ，自己 | split_after_one_token: 自己 / 她 / 她那 / 自己的 / 让她 / 因为她 / 因为 / 如今 (oracle 自己) |
| **6** | lonely life | · | 的孤寂老去的人生 | split_after_one_token: 自己 / 她那 / 她 / 因为她 / 让她 / 希望 / 从此 (oracle 自己) |
| **7** | had still power to | · | ，仍能 | split_after_one_token: 她那 / 自己 / 她 / 让她 / 在她 (oracle 自己) |
| 8 | send a ray of golden | ，她那古老而孤独的生命仍有力量， | · |  |

## YOU0000001840_42 chunks 19..24 (disagreement 4, word-align wrote in 4, resolved by future_sampling)

source: They're making heart-rending decisions in a society that's often inhospitable to vulnerability and difference about whether their family has the wherewithal to care for a child with particular needs. Courts that are willing even to entertain these grievances, usually under the pejorative of wrongful birth,

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| 17 | with particular | · | 有特殊 | split_first_token: 照顾 / 承担 / 负担 / 去 / 照料 / 为 (oracle 照顾) |
| 18 | needs.  | 照顾有特殊需求的孩子。 | 需求的孩子。 |  |
| **19** |  | · | · | silence |
| **20** |  | · | · | silence |
| **21** | Courts that are willing | · | 愿意 | split_first_token: 愿意 / 那些 / 法院 / 在 (oracle 那些) |
| **22** | even to | · | 甚至 | split_first_token: 法院 / 那些 / 愿意 / 一些 / 甚至 / 有些 / 在 / 当 (oracle 愿意) |
| **23** | entertain these | · | 考虑这些 | split_first_token: 法院 / 愿意 / 那些 / 一些 / 即使 / 甚至 / 法庭 / 即使是 (oracle 那些) |
| **24** | grievances,  | · | 申诉的法院， | split_first_token: 愿意 / 法院 / 那些 / 即使 (oracle 那些) |
| 25 | usually under the | 愿意受理这些申诉的法院，通常 | 通常 |  |

## AUD0000000026_673 chunks 20..26 (disagreement 6, word-align wrote in 4, resolved by future_sampling)

source: He came to follow Margaret to the quiet churchyard on the hill-side. Christina had chosen the place where her grave should be Christina, who had been with her at the end, who had seen the amazing radiance of her face, When the end came. All night she had lain in a state of profound unconsciousness, From which they had not thought she would ever rally.

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| 18 | face, When the end | 亲眼目睹了她 | 面容上那神奇的光辉的人，当尽头 |  |
| 19 | came.  | 临终时脸上那令人惊叹的光芒。 | 来临时。 |  |
| **20** |  | · | · | silence |
| **21** | All night | · | 整整一夜 | split_first_token: 当 / 整 / 整个 / 整整 / 直到 / 她 / 黎明 (oracle 当) |
| **22** | she had lain in a | · | ，她都处于 | split_first_token: 整整 / 整个 / 当 / 整 / 那一 / 直到 (oracle 当) |
| **23** | state of | · | · | split_first_token: 整整 / 整个 / 整 / 当 / 从 / 黎明 / 在 / 那一 (oracle 当) |
| **24** | profound | · | 深度 | split_first_token: 整整 / 当 / 整 / 整个 / 经过 (oracle 当) |
| **25** | unconsciousness,  | · | 昏迷之中， | split_first_token: 当 / 直到 / 在 / 整整 / 整 / 尽管 (oracle 当) |
| **26** | From which | · | · | split_first_token: 当 / 整整 / 整 / 直到 / 整个 (oracle 当) |
| 27 | they had | 当生命终结时，她整夜都处于深度昏迷状态 | 他们 |  |

## AUD0000000026_502 chunks 0..3 (disagreement 3, word-align wrote in 2, resolved by future_sampling)

source: And the people the very few people we knew in the village, were only acquaintances. There is nobody in the whole world who could vouch for my innocence. It is a curious predicament. We can only ask Dr. Fergusson's advice, and act upon it. I wish I could understand why there is something so oddly familiar about your face and voice. Her own low voice was puzzled.

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| **0** |  | · | · | silence |
| **1** | And the people | · | 而 | split_first_token: 人们 / 而 / 于是 / 随后 / 当 / 人们在 / 人民 / 然而 (oracle 而我们) |
| **2** | the very | · | · | split_after_one_token: 人们 / 那些人 / 这些人 / 我们在 / 村里 (oracle 我们在) |
| **3** | few people we knew in the | · | 我们在 | split_first_token: 而我们 / 而 / 以及 / 而在 / 停电 / 随着 / 我们 / 而那些 (oracle 而我们) |
| 4 | village, were | 而我们村里认识的那寥寥数人， | 这个村子里认识的那些人，寥寥无几， |  |

## AUD0000000103_46 chunks 4..6 (disagreement 3, word-align wrote in 2, resolved by future_sampling)

source: He was so determined not to break down. Of Father we saw very little he was terribly busy. But when he was at home, he seemed to be always whistling, or humming a tune, Or making jokes. How pleased father seems to be about going so far away, I said once to Haddie. But he did not answer.

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| 2 | determined not to | · | 下定决心不让 | split_first_token: 他 / 他在 / 在 (oracle 他) |
| 3 | break down. | 他下定决心不崩溃。 | 自己崩溃。 |  |
| **4** |  Of | · | · | split_first_token: 对于一个 / 对于 / 关于 / 面对 / 当然 / 尤其是 / 特别是 / 尤其 (oracle 我们) |
| **5** | Father we saw very | · | 我们 | split_first_token: 我们 / 关于 / 至于 / 父亲 / 对于 / 从 / 我们对 / 鉴于 (oracle 我们) |
| **6** | little | · | 很少见到父亲 | split_first_token: 我们 / 关于 / 至于 / 除了 / 对于 / 在我们 / 直到 / 在 (oracle 我们) |
| 7 | he was | 我们几乎见不到父亲， | ，他 |  |

## POD0000000430_33 chunks 1..6 (disagreement 6, word-align wrote in 3, resolved by future_sampling)

source: ah rather tawdry human world that is Very much like the world that we know today. And you find that so many of the buddha's teachings are not stated as kind of final, dogmatic truths, but they emerge in the interactions he has with the people of his time. So the more that I've delved into this,

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| 0 | ah | 啊， | 啊 |  |
| **1** | rather | · | · | split_first_token: 不如 / 这对 / 对 / 倒 / 反而 / 更 / 而不是 / 与其 (oracle 一个) |
| **2** | tawdry | · | · | split_first_token: 反而 / 这 / 倒是 / 那 / 作为 / 更像是 / 倒 /  rather (oracle 一个) |
| **3** | human | · | · | split_first_token: 倒是 / 这 / 倒 / 更 / 那 / 反而 / 这是一种 / 这种 (oracle 一个) |
| **4** | world that | · | ，那个相当俗气的人间世界 | split_first_token: 而是 / 那个 / 一个 / 这个 / 那 (oracle 一个) |
| **5** | is  | · | 罢了 | split_first_token: 一个 / 那个 / 而是 / 反而是 / 这个 / 那 (oracle 一个) |
| **6** | Very much | · | 非常 | split_first_token: 一个 / 那个 / 而是 / 这个 / 那 (oracle 一个) |
| 7 | like the world that | 一个相当庸俗的人类世界， | 像 |  |

## POD0000000985_26 chunks 0..3 (disagreement 4, word-align wrote in 2, resolved by future_sampling)

source: Sight gives us the surface what we miss when we don't have song is the means of creating a community, Of creating a whole out of a group of people. And it doesn't matter if it's a group of people in an old folk's home that can't really sing anymore, or if it's a kindergarten classroom, or a nursery school classroom,

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| **0** | Sight | · | 视觉 | split_first_token: 远眺 / 远 / 远处的 / 整个 / 全 / 全景 / 城市 / 地平 (oracle 视觉) |
| **1** | gives us the | · | 给予我们表象 | split_after_one_token: 赋予 / 使我们 / 让我们 / 给了我们 / 为我们 / 给我们 / 使 / 给我们的 (oracle 给予) |
| **2** | surface | · | · | split_after_one_token: 赋予 / 让我们 / 为我们 / 使我们 / 使 / 给我们 / 只能 / 只 (oracle 给予) |
| **3** | what we | · | · | split_after_one_token: 赋予 / 为我们 / 给予 / 让我们 / 给了我们 / 只 / 使我们 / 通过 (oracle 给予) |
| 4 | miss when we | 视觉赋予我们表象，而 | ，而当我们 |  |

## YOU0000010373_43 chunks 5..8 (disagreement 3, word-align wrote in 2, resolved by future_sampling)

source: But he, too, is rescued from what at one moment appeared to be almost certain death. Pictures to remember, Just in case anyone tells you that from now on the Jap war is nothing to worry about.

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| 3 | moment appeared to be almost | 那一刻看似几乎 | 了那一刻几乎 |  |
| 4 | certain death.  | 必死的境地中被救了出来。 | 注定死亡的境地。 |  |
| **5** |  | · | · | silence |
| **6** | Pictures to | · | · | split_first_token: 这些 / 将在 / 要 / 图片 / 用于 / 在 / 即将 / 挂在 (oracle 值得) |
| **7** | remember, Just in | · | 值得铭记的影像，以防 | split_first_token: 值得 / 这些 / 令人 / 照片 / 那些 / 在 (oracle 值得) |
| **8** | case anyone tells | · | 有人告诉 | split_first_token: 值得 / 这些 / 留下 / 拍下 / 令人 (oracle 值得) |
| 9 | you that from | 值得铭记 | 你们， |  |

## AUD0000000026_10 chunks 0..3 (disagreement 4, word-align wrote in 3, resolved by future_sampling)

source: Had hitherto failed to lead him in the desired direction. My dear Rupert, his young cousin said solemnly, after a pause,

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| **0** | Had | · | · | split_first_token: 如果 / 一直 / 如果没有 / 已经 / 等了 / 等待 / 一直在 / 如果他 (oracle 此前) |
| **1** | hitherto | · | 到目前为止 | split_after_one_token: ， / 未能 / 在 / 一直在 / 已在 / 在面对 / 已开始 / 一直是 (oracle ，) |
| **2** | failed to lead | · | ，一直未能 | split_first_token: 此前 / 迄今为止 / 直到 / 由于 / 迄今 / 一直 (oracle 此前) |
| **3** | him in the | · | 将他引向 | split_first_token: 迄今为止 / 此前 / 至今 / 直到 / 到目前为止 / 一直 / 在此之前 / 尽管 (oracle 此前) |
| 4 | desired | 迄今为止， | 期望的 |  |

## YOU0000017148_39 chunks 5..10 (disagreement 6, word-align wrote in 3, resolved by future_sampling)

source: Mick also then sent out a press release which then promptly went, as they say in the common terminology, went completely viral on the internet, ending up on all sorts of web servers, News outlets. I was interviewed over the um over the telephone by news stations all over the world. I had emails from NORWAY and BRAZIL and FRANCE and getting information,

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| 3 | release | · | 新闻稿 | split_first_token: 发布 / 发布了 / 立即 / 就 / 被迫 (oracle 发布) |
| 4 | which then | 发布了一份新闻稿， | ，随后 |  |
| **5** | promptly went, | · | · | split_first_token: 该 / 随即 / 但 / 但该 / 这份 / 并 / 迅速 / 结果 (oracle 正如) |
| **6** | as they say in the | · | 正如 | split_first_token: 正如 / 该 / 随即 / 紧接着 / 随后 / 结果 / 这份 / 但 (oracle 正如) |
| **7** | common terminology, | · | 人们常说的那样， | split_first_token: 该 / 按照 / 随即 / 正如 / 但 / 随后 / 这份 / 据 (oracle 正如) |
| **8** | went completely | · | · | split_first_token: 正如 / 结果 / 这份 / 但 / 按照 / 该 / 随即 (oracle 正如) |
| **9** | viral on the | · | · | split_first_token: 正如 / 该 / 按照 / 这份 / 随即 / 据 / 结果 / 出于 (oracle 这份) |
| **10** | internet,  | · | 这份新闻稿在互联网上迅速病毒式传播开来。 | split_first_token: 正如 / 这份 / 按照 / 该 / 结果 / 随即 / 尽管 (oracle 正如) |
| 11 | ending up on | 这份新闻稿随即按照通俗说法在互联网上彻底走红， | 最终 |  |

## AUD0000000227_225 chunks 2..5 (disagreement 4, word-align wrote in 4, resolved by source_sentence_end)

source: I listened, and heard a soft rushing sort of noise and a low crackling and snapping. I did not know what it was, But there was something in the sound so strange that it made me tremble all over. The other horses were all awake some were pulling at their halters, others stamping. At last I heard steps outside,

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| 0 | I | · | 我 | split_first_token: 我 / 我决定 / 我对 / 我希望 / 我可以 / 我将 / 恐怕 / 我没 (oracle 我) |
| 1 | listened, and heard a | 我听着， | 听了听，听见一种 |  |
| **2** | soft rushing | · | 柔和 | split_after_one_token: 一阵 / 一股 / 一种 / 潺潺 / 水 / 水流 / 桥 / 了一阵 (oracle 一种) |
| **3** | sort of | · | 的呼呼 | split_first_token: 听到 / 听见 / 听到了 / 突然 / 忽然 (oracle 听到) |
| **4** | noise and a low | · | 声，还有一阵低沉 | split_after_one_token: 一种 / 一阵 / 了一种 / 隔壁 / 通风 (oracle 一种) |
| **5** | crackling | · | 的噼啪 | split_after_one_token: 一种 / 一阵 / 从 / 了一种 / 窗帘 / 地板 (oracle 一种) |
| 6 | and snapping.  | 听到一种轻柔的呼啸声，以及低沉的噼啪和爆裂声。 | 声和爆裂声。 |  |

## YOU0000015629_64 chunks 12..17 (disagreement 4, word-align wrote in 4, resolved by future_sampling)

source: In fact the TIMES and the recent rise in hate crimes teach us that divisiveness and isolation spa inspire more violence. Division and isolationism They are the problems. They are not the solutions.

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| 10 | inspire | · | 只会激起 | split_first_token: 会 / spa / 正在 / 加剧 / 主义 (oracle 主义) |
| 11 | more violence. | 会助长更多的暴力行为。 | 更多的暴力。 |  |
| **12** |   | · | · | silence |
| **13** | Division | · | 分裂 | split_first_token: 将其 / 分裂 / 将 / 这种 / 划分为 / B / 部门负责人 / 部门 (oracle 分裂) |
| **14** |  | · | · | silence |
| **15** | and | · | 与 | split_first_token: 对 / 分裂 / 对该 / 这两个 / 对整个 / 以及对 / 对所有 / 区域 (oracle 分裂) |
| **16** | isolationism  | · | 孤立主义 | split_first_token: 分裂 / 分歧 / 几十 / 数十 / 在 / 在接下来的 / 在未来的 (oracle 分裂) |
| **17** | They | · | 它们 | split_first_token: 分裂 / 他们 / 他们认为 / 在 / 他们将 / 关于 / 对于 (oracle 分裂) |
| 18 | are the | 分裂和孤立主义 | 就是 |  |

## YOU0000001576_44 chunks 11..15 (disagreement 5, word-align wrote in 3, resolved by future_sampling)

source: All of the proceeds raised will help ten local recipients in need. Mr. Speaker, I would like to ask that you and members of THIS HOUSE OF ASSEMBLY please join me in recognizing the organizers and volunteers of the Burg Classic charity hockey tournament and wishing them continued success in the years to come.

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| 9 | HOUSE OF ASSEMBLY | 本院议员 | 立法议会的各位议员 |  |
| 10 | please join me in | 们与我一同 | 与我 |  |
| **11** | recognizing the | · | 一同感谢 | split_first_token: 认可 / 表彰 / 肯定 / 确认 / 铭记 / 缅怀 / 纪念 (oracle 认可) |
| **12** | organizers and | · | · | split_after_one_token: 组织者 / 组织 / 本次 / 此次 / 为 / 那些 / 使 / 这些 (oracle “) |
| **13** | volunteers of the | · | · | split_after_one_token: 近期 / 最近 / 那些 / 为 / 即将 / 即将到来的 /  upcoming / 长期 (oracle “) |
| **14** | Burg Classic | · | 布格经典 | split_after_one_token: “ / B / 并 / 去年 / 今年 / 本届 / 最近 / 近期 (oracle “) |
| **15** | charity hockey tournament | · | 慈善冰球赛的组织者和志愿者 | split_after_one_token: “ / 并 / 在 / 上周 (oracle “) |
| 16 | and wishing | 认可“伯克经典”慈善曲棍球锦标赛的组织 | 们，并祝愿 |  |

## POD0000000504_56 chunks 0..5 (disagreement 6, word-align wrote in 2, resolved by future_sampling)

source: We can face the future without fear if we know we do not face it alone Bishop Schori? We share many of the same forms of prayer Prayer as awareness and attending.

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| **0** | We | · | · | split_first_token: 我们 / 我们对 / 我们将 / 我们应该 / 我们知道 / 我们无法 / 由于 / 大厅 (oracle 如果我们) |
| **1** | can face the | · | · | split_first_token: 我们可以 / 我们可以通过 / 我们能够 / 如果我们 / 只要我们 / 如果 (oracle 如果我们) |
| **2** | future | · | · | split_first_token: 我们可以 / 我们可以通过 / 面对 / 我们能够 / 我们 / 即使 / 尽管 / 如果我们 (oracle 如果我们) |
| **3** | without fear | · | · | split_first_token: 我们可以通过 / 我们可以 / 只要我们 / 如果我们 / 通过 / 我们 / 相反 / 当我们 (oracle 如果我们) |
| **4** | if we | · | 如果我们 | split_after_one_token: 把 / 能在 / 能从 / 通过 / 从 / 专注于 / 即使在 / 即使 (oracle 知道) |
| **5** | know we do | · | 知道 | split_after_one_token: 知道 / 知道自己 / 明白 / 深知 / 认识到 / 意识到 (oracle 知道) |
| 6 | not face it | 如果我们知道我们并非 | 并不 |  |

## YOU0000005077_177 chunks 18..20 (disagreement 3, word-align wrote in 2, resolved by future_sampling)

source: the impact of anti-trafficking laws, And that the greatest risks for violence and sexual assault came not from their clients but from the police. For many who identify as transgender, human rights get lost at this intersection of discrimination, sex work, Law enforcement, and anti-trafficking initiatives.

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| 16 | identify as | · | 自我认同为 | split_first_token: 自 / 认同 / 自我 / 在社会 / 在社区 / 在 / 在其 / 寻求 (oracle 自) |
| 17 | transgender,  | 认同为跨性别的人来说， | 跨性别者的人来说， |  |
| **18** | human rights get | · | 人权 | split_first_token: 人权 / 在人 / 在 / 他们的 / 缺乏 / 由于 / 如果没有 / 在这个 (oracle 人权) |
| **19** | lost at this | · | 在这个 | split_after_one_token: 在这一 / 在这个 / 在 / 在此 / 在这些 / 在这场 / 在社会 / 在这种 (oracle 在) |
| **20** | intersection of | · | · | split_first_token: 在人 / 人权 / 在这个 / 在 / 在这一 / 在社会 / 在许多 (oracle 人权) |
| 21 | discrimination, sex | 人权在歧视 | 歧视与性 |  |

## POD0000006243_100 chunks 17..19 (disagreement 3, word-align wrote in 2, resolved by source_sentence_end)

source: Reaching developers and technical audiences is not easy, And we've spent the last four years developing a trusted relationship with our audience. We don't accept every advertiser, because we work closely with our advertisers and we make sure that the product is something that can be useful to our listeners. Developers are always looking to save time and money and developers are happy to purchase products that fulfill this goal.

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| 15 | with our | · | 与 | split_first_token: 与 / 与客户 / 与合作 / 直接与 / 与当地 / 与他们 (oracle 与) |
| 16 | advertisers and we make sure | 与广告主紧密合作，确保 | 广告商紧密合作，并确保 |  |
| **17** | that the product is | · | 其产品 | split_after_one_token: 符合 / 达到 / 具备 / 不存在 / 与 / 高质量 / 的高质量 / 高品质 (oracle 对) |
| **18** | something that can be | · | · | split_after_one_token: 能够 / 具备 / 是 / 确实 / 是我们 / 具有 / 能够为 / 能够在 (oracle 对) |
| **19** | useful to our | · | 对我们 | split_after_one_token: 对 / 对我们的 / 确实 / 对我们 / 能够满足 / 对用户 (oracle 对) |
| 20 | listeners.  | 产品对听众确实有用。 | 的听众真正有用。 |  |

## AUD0000000003_697 chunks 9..11 (disagreement 3, word-align wrote in 3, resolved by source_sentence_end)

source: In every respect like the one he had envied. He was nearly beside himself with joy, And in his new life the old one was soon forgotten. It was now the beginning of summer, And each day the sun blazed more fiercely. One morning the heat was so great that the stone-cutter could scarcely breathe,

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| 7 | with joy,  | · | 欣喜若狂。 | split_first_token: 他 / 当 / 听到 / 在 / 收到 / 飞机 / 尽管 (oracle 他) |
| 8 | And in | 他高兴得几乎忘乎所以， | 在 |  |
| **9** | his new life | · | 他的新生活 | split_first_token: 在新 / 在新的 / 在他 / 在他的 / 并在 / 而在 / 然而 / 但在 (oracle 在新的) |
| **10** | the old one | · | 中，旧日的 | split_first_token: 而在 / 而 / 在新 / 在他 / 在新的 / 然而 (oracle 在新) |
| **11** | was soon | · | 生活很快就被 | split_first_token: 而在 / 而 / 在新 / 在新的 / 在他 / 在他的 / 然而 (oracle 在新) |
| 12 | forgotten.  | 在新的生活中，旧的生活很快就被遗忘了。 | 遗忘了。 |  |

## AUD0000000169_478 chunks 0..3 (disagreement 4, word-align wrote in 3, resolved by future_sampling)

source: and a chin that might have subsided into a double chin but for the vehement emphasis in which it was constantly required to assist but he was such a true gentleman in his manner, so chivalrously polite, his face was lighted by a smile of so much sweetness and tenderness, and it seemed so plain that he had nothing to hide,

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| **0** | and a | · | 以及一个 | split_first_token: 和 / 并且 / 一阵 / 以及 / 然后 / 随后 / 并 / 一大 (oracle 下巴) |
| **1** | chin that | · | · | split_first_token: 以及 / 还 / 下巴 / 和 (oracle 还) |
| **2** | might have | · | 本可能 | split_after_one_token: 下巴 / 一个 / 可能 / 一张 / 一副 / 可能被 / 他的 (oracle 下巴) |
| **3** | subsided into a double | · | 下垂成 | split_after_one_token: 可能 / 或许 / 因 / 似乎 / 的线条 / 本 / 原本 / 上 (oracle 或许) |
| 4 | chin but | 下巴原本可能已松弛成双下巴， | 双下巴 |  |

## YOU0000001904_98 chunks 0..2 (disagreement 3, word-align wrote in 3, resolved by future_sampling)

source: Each separate exchange would require a different money. In fact, since money means a general medium of exchanges, it is doubtful if the very concept of money would any longer apply.

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| **0** | Each | · | 每次 | split_first_token: 每位 / 该 / 每个 / 委员会 / 部门的 / 该项目 / 项目 / 参加 (oracle 每一次) |
| **1** | separate exchange | · | 单独的交换 | split_first_token: 每次 / 每一 / 每一次 / 每个 / 每 / 每项 / 双方 / 两个 (oracle 每一次) |
| **2** | would require a | · | 都需要 | split_first_token: 每次 / 每一次 / 每个 / 每一 / 每项 / 每 / 如果 (oracle 每一次) |
| 3 | different money. In | 每次单独的交换都需要不同的货币。 | 不同的货币。 |  |

## POD0000011490_44 chunks 0..2 (disagreement 3, word-align wrote in 2, resolved by future_sampling)

source: A taxation regime to achieve this end was eventually outlined in a white paper or ministerial discussion paper. Only this year, after years of lobbying did the commonwealth concede that these funds were not assessable for taxation purposes until they were distributed to native title holders. For almost five years, the taxation issues have been in question,

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| **0** | A | · | · | too_few_futures:  (oracle None) |
| **1** | taxation regime to | · | 为 | split_first_token: 一项 / 一种 / 一个 / 为 / 旨在 / 通过 / 政府 / 由政府 (oracle 为实现) |
| **2** | achieve this end was | · | 实现这一目标 | split_first_token: 为实现 / 为 / 为了实现 / 政府 / 上周 / 为解决 (oracle 为实现) |
| 3 | eventually | 为实现这一目标 | ，最终 |  |

## POD0000006238_71 chunks 0..3 (disagreement 3, word-align wrote in 2, resolved by future_sampling)

source: And the adoption of it has brought a lot of changes to how people are thinking about the architecture of their back-end infrastructure, as well as the discussions around cloud providers and how you should think about your cloud provider strategy and when I started covering the space, I got the impression that,

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| **0** |  | · | · | silence |
| **1** | And the | · | 而 | split_first_token: 而 / 观众 / 然后 / 人群 / 观众们 / 随后 / 参与者 / 于是 (oracle 而) |
| **2** | adoption of it | · | 它的采用 | split_first_token: 而 / 它的 / 而其 / 其 / 并且 / 而且 / 然而 / 预计 (oracle 而) |
| **3** | has | · | · | split_first_token: 而 / 它的 / 而其 / 而且 / 其 / 尽管 / 多年来 / 而在 (oracle 而) |
| 4 | brought a lot of | 而它的采用 | 带来了 |  |

## AUD0000000167_734 chunks 3..6 (disagreement 4, word-align wrote in 3, resolved by source_sentence_end)

source: I suspected that Mr. Carter had not been entirely successful in meeting Miss Knapp's ideas of what an escort should be. I didn't suppose you could find anything stupid, I said. I am intensely interested, she retorted, But unfortunately the list of subjects has come to an end. You might have begun at the beginning again. He did, she whispered,

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| 1 | I suspected that | 我怀疑 | 我怀疑 |  |
| 2 | Mr. Carter had | 卡特先生 | 卡特先生 |  |
| **3** | not been entirely | · | · | split_first_token: 对 / 并没有 / 并未 / 并非 / 关于 / 在整个 / 在与 / 从未 (oracle 在与) |
| **4** | successful in | · | 在 | split_first_token: 未能 / 并没有 / 在他 / 并未 / 在与 / 此前 / 在向 / 在执行 (oracle 在与) |
| **5** | meeting Miss Knapp's | · | 满足Knapp小姐 | split_first_token: 未能 / 在与 / 在处理 / 在执行 / 并没有 / 并未 (oracle 在与) |
| **6** | ideas of what an | · | 心目中 | split_first_token: 在与 / 未能 / 并未 / 尽管 (oracle 在与) |
| 7 | escort should be. | 在与克纳普小姐对护送者应有形象的设想相契合方面，并未完全成功。 | 护卫应有形象方面，并未完全成功。 |  |

## POD0000000049_13 chunks 17..24 (disagreement 4, word-align wrote in 2, resolved by future_sampling)

source: And it's probably because they heard that that's how Frank Lloyd Wright intended and they want to see it that way. And so most designers and curators plan for it to be experienced both ways. And in fact, Most visitors that I talk to walk up and then walk down. so it makes sense that the show should be able to read in both ways This isn't the only big difference from how Frank Lloyd Wright envisioned the Guggenheim.

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| 15 | and then walk | · | 再 | split_first_token: 都是 / 都会 / 会 / 在 / 只是 (oracle 都是) |
| 16 | down. so it makes sense | 都是先向上走，然后再向下走。因此， | 下来，因此 |  |
| **17** | that the show should be able to | · | 展览能够 | split_first_token: 展览 / 这场 / 这个 / 这项 / 当 / 考虑到 (oracle 展览) |
| **18** | read | · | · | split_after_one_token: 应当 / 能够 / 理应 / 系统 / 内容 / 的内容 / 采用 / 的 (oracle 能够) |
| **19** | in both | · | · | split_after_one_token: 应当 / 设计 / 的设计 / 内容 / 应该 / 的 / 界面 / 系统 (oracle 能够) |
| **20** | ways  | · | 双向解读也合情合理。 | split_first_token: 展览 / 尽管 / 即使 / 即便 / 对于 / 对于那些 / 既然 (oracle 展览) |
| **21** |  | · | · | silence |
| **22** |  | · | · | silence |
| **23** |  | · | · | silence |
| **24** |  | · | · | silence |
| 25 | This isn't | 展览能够以两种方式来解读是合理的。 | 这并非 |  |

## POD0000011343_65 chunks 10..12 (disagreement 3, word-align wrote in 3, resolved by future_sampling)

source: Also, with AFGHANISTAN, it was a multi-lateral effort with UN endorsement. That too is important. IRAQ, that was a different thing. And there are strong arguments to be made that we probably should not have been involved in that. The main, I think, arguable reason for being in that particular war was alliance dues. Now,

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| 8 | IRAQ, | · | 伊拉克则 | split_after_one_token: ， / 则 / 目前 / 正 / ： / 是 / 正处于 / 正在 (oracle 则) |
| 9 | that was a different thing. | 而伊拉克问题则完全不同。 | 完全不同。 |  |
| **10** |  And there are | · | 而且有 | split_first_token: 此外 / 并且 / 还有一些 / 而且 / 目前 / 还有许多 / 之所以 / 原因 (oracle 而且) |
| **11** | strong | · | 充分 | split_first_token: 并且 / 而且 / 目前 / 此外 / 而且有 / 水 / 我们有 / 有 (oracle 而且) |
| **12** | arguments to be made | · | 的理由认为 | split_first_token: 并且 / 而且 / 此外 / 同时 / 尽管 / 有 / 目前 / 然而 (oracle 而且) |
| 13 | that we | 并且有强有力的论据表明， | ，我们 |  |

## AUD0000000113_116 chunks 16..18 (disagreement 3, word-align wrote in 3, resolved by source_sentence_end)

source: this rude and unfeeling language hurt Aleck to the heart, And she went from the presence crying. That spectacle went to his own heart, and in his pain and shame he would have given worlds to have those unkind words back. She had uttered no syllable of reproach and that cut him. Not one suggestion that he look at his own record and she could have made, oh, so many, and such blistering ones!

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| 14 | unkind words | · | · | split_first_token: 让 / 也希望 / 也要 / 希望 / 只 / 只为 / 只求 / 只要 (oracle 也要) |
| 15 | back.  | 也要收回那些无情的话语。 | ，只求能收回那些刻薄的话。 |  |
| **16** | She had uttered | · | 她 | split_first_token: 她 / 她说 / 她在 / 她已经 / 在她 / 在 / 尽管 / 她没有 (oracle 她) |
| **17** | no syllable of | · | 一句 | split_first_token: 她 / 她没有 / 她在 / 她的 / 当 / 尽管 (oracle 她) |
| **18** | reproach and | · | 责备的话都没说， | split_after_one_token: 未曾 / 连 / 并未 / 甚至 / 从未 / 自 / 既 / 竟 (oracle 竟) |
| 19 | that cut him. | 她连一句责备的话都没有说，而这恰恰最让他心碎。 | 这反而更刺痛了他。 |  |

## AUD0000000103_125 chunks 13..15 (disagreement 3, word-align wrote in 3, resolved by future_sampling)

source: And at last losing my way in the streets. I had meant to go to Mrs. Selwood's, Or at least to get her address and write to her but where was I now what should I do? My head grew dizzy again with trying to think, And a faint miserable feeling came over me and I burst into tears. I did not cry loudly.

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| 11 | what should I | 身在何处？ | ，我该 |  |
| 12 | do?  | 我该怎么做？ | 怎么办呢？ |  |
| **13** | My head grew | · | 我 | split_first_token: 我的 / 突然 / 突如其来的 / 随着 / 风暴 / 暴风雨 / 猛然 / 那段 (oracle 我) |
| **14** | dizzy again with trying to | · | 再次因努力 | split_first_token: 我 / 我的 / 为了 / 试图 (oracle 我) |
| **15** | think,  | · | 思考而感到头晕。 | split_first_token: 我 / 我的 / 当我 / 尽管 (oracle 我) |
| 16 | And a faint | 我努力思考，头又晕了起来， | 一种微弱 |  |

## POD0000014557_25 chunks 14..16 (disagreement 3, word-align wrote in 3, resolved by future_sampling)

source: and he believes that they're enormously active, he can see all the things they're up to, He studies how they reproduce and so forth. And from that moment, you can say, people know that germs exist. Now there's also a very well established theory which says that one of the causes of disease might be some sort of little seed that gets into the body,

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| 12 | know that | 人们知道 | 知道 |  |
| 13 | germs exist.  | 细菌是存在的。 | 细菌存在了。 |  |
| **14** | Now there's also a | · | 现在还有一种 | split_after_one_token: ， / 也有 / 还有一个 / 还有 / 也有可能 / 该 / 情况 / 由于 (oracle 还有一个) |
| **15** | very well | · | 非常 | split_after_one_token: ， / 也有 / 还有一个 / 还有一种 / 对于 / 也 / 在 / 医学 (oracle 还有一个) |
| **16** | established theory | · | 成熟的理论 | split_after_one_token: 还有一个 / 也有 / 还有一种 / ， / 也存在 / 关于 (oracle 还有一个) |
| 17 | which says | 现在还有一个非常成熟的理论， | 认为 |  |

## AUD0000000104_74 chunks 0..2 (disagreement 3, word-align wrote in 3, resolved by future_sampling)

source: That is what I mean by not being reciprocal and you will find it in all that they do as in all that is done by savages. Here, again, It is very necessary to avoid confusing this soul of the savage with mere savagery in the sense of brutality or butchery in which the Greeks, the French and all the most civilised nations have indulged in hours of abnormal panic or revenge.

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| **0** | That | · | 这 | split_first_token: 那是 / 那 / 这是一个 / 那是一个 / 那个 / 这是 / 这 / 这就是 (oracle 这就是) |
| **1** | is what I mean by | · | 就是我所说 | split_after_one_token: 我所 / 我的 / 我说 / 我要 / 我对 / 我在 / 我想 / 我不 (oracle 我所) |
| **2** | not being | · | 的缺乏 | split_after_one_token: 我的 / 我说 / 我不 / 我所 / 我在 / 我对 / 我想 / 我要 (oracle 我所) |
| 3 | reciprocal | 这就是我所指的 | 互惠 |  |

## POD0000013209_5 chunks 4..6 (disagreement 3, word-align wrote in 2, resolved by future_sampling)

source: How it learns to store information, memory. And have you got any insight, given that this has been your lifetime career and your major international contribution, why genes for intellect are on the x chromosome?

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| 2 | store | · | 存储 | split_first_token: 它 / 它是 / 其 / 深度 / 深度学习 / 如何 (oracle 它) |
| 3 | information, memory. | 它是如何学习存储信息的，记忆。 | 信息和记忆 |  |
| **4** | And have you got any | · | · | split_first_token: 你 / 你对 / 你有没有 / 你有什么 / 您 / 您对 / 关于 / 你是否 (oracle 鉴于) |
| **5** | insight, given that this | · | 的？鉴于这 | split_after_one_token: 这是 / 这是一个 / 这是我们 / 这种情况 / 这 / 你现在 / 你 / 这一 (oracle 这) |
| **6** | has been your lifetime | · | 已是你 | split_after_one_token: 你 / 这 / 您 / 这是 / 你已经 (oracle 这) |
| 7 | career and your | 鉴于这已成为你毕生的职业 | 毕生的职业生涯以及你 |  |

## POD0000011597_21 chunks 16..18 (disagreement 3, word-align wrote in 3, resolved by future_sampling)

source: You've got a lot of power that you can use to manoeuvre a ship much better than you you can with thrusters. And then on the the main engines themselves we now have systems where we can use oil or we can use natural gas. But other technologies as well are improving,

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| 14 | oil or we can | · | 油或 | split_first_token: 这样的 / 了一些 / 系统 / 可以使用 / 使用 (oracle 可以使用) |
| 15 | use natural gas. | 可以使用石油或天然气的系统。 | 天然气的系统。 |  |
| **16** |  But | · | 但 | split_first_token: 但 / 但我们 / 但我 / 然而 / 但现在 / 但他们 / 但实际上 / 但在 (oracle 但) |
| **17** | other | · | 其他 | split_first_token: 但 / 然而 / 但在 / 但对于 / 同时 (oracle 但) |
| **18** | technologies as | · | 技术 | split_after_one_token: 其他 / 正如 / 与此同时 / 还有其他 / 与其他 (oracle 其他) |
| 19 | well are improving, | 但其他技术也在不断进步， | 也在不断进步， |  |

## POD0000005366_54 chunks 5..7 (disagreement 3, word-align wrote in 3, resolved by future_sampling)

source: If you have a short-run goal, a long-run goal, and a middle-term goal, Then you could always be approaching a goal, and that's the healthy way to stimulate dopamine. Cause as your brain, you only need to get one step closer for your brain to say, wow, it's coming, it's coming, and that stimulates dopamine. And if you have a few goals,

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| 3 | a middle-term | · | 一个中期 | split_after_one_token: 和一个 / ， (oracle 和一个) |
| 4 | goal, Then you | 目标和一个中期目标，那么 | 目标，那么你 |  |
| **5** | could always be | · | 总是 | split_first_token: 你就 / 你就可以 / 你可能 / 你可以 / 你可能会 / 随着时间的推移 / 你将 / 面对 (oracle 你就) |
| **6** | approaching a | · | 在接近一个 | split_after_one_token: 始终 / 能够 / 总能 / 可能 / 总 / 有可能 / 总是 (oracle 始终) |
| **7** | goal, and that's | · | 目标，这才是 | split_after_one_token: 始终 / 能够 / 总能 / 总 / 可能 / 总是 (oracle 始终) |
| 8 | the healthy way to | 你就始终在接近某个目标，这是 | · |  |

## AUD0000000035_146 chunks 17..20 (disagreement 4, word-align wrote in 3, resolved by future_sampling)

source: But, nevertheless, Clara, though she made no outward fuss, Knew that inwardly she was not as calm about the man's coming as she would have wished herself to be. He arrived about five o'clock in a gig from TAUNTON. Five was the ordinary dinner hour at Belton, but it had been postponed till six on this day, In the hope that the cousin might make his appearance at any rate by that hour.

| chunk | source | consensus | word-align | why consensus waited |
|---|---|---|---|---|
| 15 | o'clock in a gig | 他大约在五点时分 | 五点钟乘一辆 |  |
| 16 | from TAUNTON.  | ，从陶顿乘着一辆轻便马车抵达。 | 从塔姆顿来的轻便马车到了。 |  |
| **17** | Five | · | 五点 | split_first_token: 五 / 在 / 五个 / 五点 / 会议 / 距离 / 有五 / 有 (oracle 五点) |
| **18** | was the ordinary | · | 是 | split_after_one_token: ， / 正是 / 这个 / 时分 / 是在 / 是被 / 对于 / 这一 (oracle 本是) |
| **19** | dinner hour at | · | · | split_after_one_token: 正是 / 通常是 / 本是 / 是一 / 是他们 / 在他们 (oracle 本是) |
| **20** | Belton, but it | · | 贝顿府平常的晚餐时间。但 | split_after_one_token: 本是 / 正是 / 通常是 / 原本是 / 曾是 (oracle 本是) |
| 21 | had been | 五点本是贝尔顿的常规晚餐时间， | · |  |
