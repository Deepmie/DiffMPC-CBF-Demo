## 本文件是为了给codex/cursor等agent阅读的。

本项目的结构如下：
```structure
src/diffmpc_cbf
    base # 一些基础组件
    diffmpc_cbf_parallel.py # 主要算法分支
    ... # 其他文件

examples
    metadrive-parallel # 目前的主要运行入口
        experiment/
            cr-br/ # 冻结了dyanmic的实验
                main.py # 新的入口文件
                trainer.py # 新的训练代码
                perf.py # 可视化代码
        env/
            __init__.py # 初始化文件
            parallel.py # 并行环境的主代码
            transitor.py # 涉及算法与环境交互的中转器
            worker.py # 子进程函数
            config.py # 环境配置代码
        main.py # 入口文件
        trainer.py # 训练器代码
        system.py # 该环境的cost, dynamic, barrier等定义入口
        test_... # 不太重要的测试代码
        net.py # 定义cost, dynamic, barrier等需要的神经网络
    
    ... # 其他不重要的示例
```

### 说明： 
1. 本项目中始终遵循的调试准则：
```important调试流程
在本会话中，每次我要求你调试文件的时候，首先检查根目录下src/diffmpc_cbf/*中的文件，examples/metadrive/*中的文件是否发生变化，如果有，首先同步到你自己的工作区文件夹下：./.cursor/workspace/*（或者./.codex/workspace/*）， 这里有我已经为你复制好的diffmpc_cbf_cp和metadrive. 为了确保./.cursor/workspace（或者./.codex/workspace）里面的metadrive使用的是当前目录下的diffmpc_cbf, 每次都使用from diffmpc_cbf_cp import xxx来调用；同时所有metadrive之前的导入方法都要替换成相对导入，例如from net import *要变成from .net import *，正如我当前示例中给你的那样。

运行：cd .cursor/workspace && uv run python -m metadrive.main （或者cd .codex/workspace && uv run python -m metadrive.main）可以成功运行算法入口，
你可以尝试修改或者添加关键文件进行你的调试

注意，你不能修改根目录下的任何文件，你只能修改.cursor/workspace/*或者./.codex/workspace/*）下面的文件。
如果你是codex, 那么上述文件夹都是./.codex/xxx，如果你是cursor, 那么上述文件夹都是./.cursor/xxx.
```

