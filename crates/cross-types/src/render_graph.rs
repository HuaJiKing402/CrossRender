//! RenderGraph：声明式帧图（无 GPU 的声明 + 编译）。
//!
//! 这里只描述"一帧由哪些 pass 组成、各自读写哪些资源"，并把它编译成
//! 一个可执行顺序：拓扑排序 + 死 pass 剔除。真正的资源分配、屏障与执行
//! 由 renderer-core 的执行器消费 [CompiledGraph] 完成。
//!
//! 不做自动屏障推导、不做异步计算队列——那是后续阶段的事。

use anyhow::{bail, Result};

/// 资源句柄：指向 [RenderGraph::resources] 的下标。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ResourceId(pub usize);

/// 资源格式（GPU 无关的枚举，执行器映射到 wgpu::TextureFormat）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResourceFormat {
    Rgba8Unorm,
    Rgba8UnormSrgb,
    Bgra8UnormSrgb,
    Rgba16Float,
    R32Float,
    Depth32Float,
    Depth24PlusStencil8,
}

/// 一个帧资源的描述。
#[derive(Clone, Debug)]
pub struct ResourceDesc {
    pub name: String,
    pub format: ResourceFormat,
    pub width: u32,
    pub height: u32,
}

/// 一个 pass 节点：名字 + 读/写资源集合。
#[derive(Clone, Debug)]
pub struct PassNode {
    pub name: String,
    pub reads: Vec<ResourceId>,
    pub writes: Vec<ResourceId>,
}

/// 声明式帧图。
#[derive(Clone, Debug, Default)]
pub struct RenderGraph {
    pub resources: Vec<ResourceDesc>,
    pub passes: Vec<PassNode>,
    /// 最终输出资源（present 目标等）；只有能贡献到输出的 pass 才会被保留。
    pub outputs: Vec<ResourceId>,
}

/// 编译结果：可执行顺序 + 存活资源。
#[derive(Clone, Debug)]
pub struct CompiledGraph {
    /// 存活 pass 在 [RenderGraph::passes] 中的下标，按执行顺序排列。
    pub order: Vec<usize>,
    /// 存活 pass 触及的资源（用于 RT 池化与生命周期管理）。
    pub live_resources: Vec<ResourceId>,
}

impl RenderGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_resource(&mut self, desc: ResourceDesc) -> ResourceId {
        let id = ResourceId(self.resources.len());
        self.resources.push(desc);
        id
    }

    pub fn add_pass(&mut self, pass: PassNode) -> usize {
        let index = self.passes.len();
        self.passes.push(pass);
        index
    }

    /// 编译：校验资源句柄 → 剔除死 pass → 拓扑排序。
    ///
    /// 死 pass：不（直接或间接）贡献到任何输出资源的 pass。
    /// 环：pass 间读写依赖成环时报错。
    pub fn compile(&self) -> Result<CompiledGraph> {
        let resource_count = self.resources.len();
        for (pass_index, pass) in self.passes.iter().enumerate() {
            for id in pass.reads.iter().chain(pass.writes.iter()) {
                if id.0 >= resource_count {
                    bail!("pass '{}' 引用了不存在的资源 {:?}", pass.name, id);
                }
            }
            let _ = pass_index;
        }
        for id in &self.outputs {
            if id.0 >= resource_count {
                bail!("输出资源 {:?} 不存在", id);
            }
        }

        // 每个资源的写者列表。
        let mut writers: Vec<Vec<usize>> = vec![Vec::new(); resource_count];
        for (pass_index, pass) in self.passes.iter().enumerate() {
            for id in &pass.writes {
                writers[id.0].push(pass_index);
            }
        }

        // 反向可达：从输出资源出发，标记所有贡献到输出的 pass。
        let mut live_pass = vec![false; self.passes.len()];
        let mut live_resource = vec![false; resource_count];
        let mut stack: Vec<usize> = Vec::new();
        for id in &self.outputs {
            live_resource[id.0] = true;
            for &writer in &writers[id.0] {
                if !live_pass[writer] {
                    live_pass[writer] = true;
                    stack.push(writer);
                }
            }
        }
        while let Some(pass_index) = stack.pop() {
            for id in &self.passes[pass_index].reads {
                if !live_resource[id.0] {
                    live_resource[id.0] = true;
                    for &writer in &writers[id.0] {
                        if !live_pass[writer] {
                            live_pass[writer] = true;
                            stack.push(writer);
                        }
                    }
                }
            }
            for id in &self.passes[pass_index].writes {
                live_resource[id.0] = true;
            }
        }

        // 在存活 pass 之间建依赖边：写者 → 读者。
        let live_indices: Vec<usize> = (0..self.passes.len()).filter(|&i| live_pass[i]).collect();
        let mut indegree = vec![0usize; self.passes.len()];
        let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); self.passes.len()];
        for &reader in &live_indices {
            for id in &self.passes[reader].reads {
                for &writer in &writers[id.0] {
                    if writer != reader && live_pass[writer] {
                        dependents[writer].push(reader);
                        indegree[reader] += 1;
                    }
                }
            }
        }

        // Kahn 拓扑排序（只排存活 pass）。
        let mut queue: Vec<usize> = live_indices
            .iter()
            .copied()
            .filter(|&i| indegree[i] == 0)
            .collect();
        let mut order = Vec::with_capacity(live_indices.len());
        while let Some(pass_index) = queue.pop() {
            order.push(pass_index);
            for &next in &dependents[pass_index] {
                indegree[next] -= 1;
                if indegree[next] == 0 {
                    queue.push(next);
                }
            }
        }
        if order.len() != live_indices.len() {
            bail!("RenderGraph 存在循环依赖，无法拓扑排序");
        }

        let live_resources = (0..resource_count)
            .filter(|&i| live_resource[i])
            .map(ResourceId)
            .collect();
        Ok(CompiledGraph {
            order,
            live_resources,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resource(name: &str) -> ResourceDesc {
        ResourceDesc {
            name: name.into(),
            format: ResourceFormat::Rgba8UnormSrgb,
            width: 320,
            height: 240,
        }
    }

    fn pass(name: &str, reads: &[ResourceId], writes: &[ResourceId]) -> PassNode {
        PassNode {
            name: name.into(),
            reads: reads.to_vec(),
            writes: writes.to_vec(),
        }
    }

    #[test]
    fn linear_chain_orders_by_dependency() {
        let mut graph = RenderGraph::new();
        let a = graph.add_resource(resource("a"));
        let b = graph.add_resource(resource("b"));
        let out = graph.add_resource(resource("out"));
        // 故意乱序添加 pass。
        graph.add_pass(pass("present", &[b], &[out]));
        graph.add_pass(pass("shadow", &[], &[a]));
        graph.add_pass(pass("main", &[a], &[b]));
        graph.outputs = vec![out];
        let compiled = graph.compile().unwrap();
        let names: Vec<_> = compiled
            .order
            .iter()
            .map(|&i| graph.passes[i].name.as_str())
            .collect();
        assert_eq!(names, ["shadow", "main", "present"]);
    }

    #[test]
    fn dead_pass_is_culled() {
        let mut graph = RenderGraph::new();
        let a = graph.add_resource(resource("a"));
        let out = graph.add_resource(resource("out"));
        let unused = graph.add_resource(resource("unused"));
        graph.add_pass(pass("main", &[], &[out]));
        graph.add_pass(pass("debug", &[a], &[unused]));
        graph.outputs = vec![out];
        let compiled = graph.compile().unwrap();
        assert_eq!(compiled.order.len(), 1);
        assert_eq!(graph.passes[compiled.order[0]].name, "main");
        assert!(!compiled.live_resources.contains(&unused));
    }

    #[test]
    fn cycle_is_rejected() {
        let mut graph = RenderGraph::new();
        let a = graph.add_resource(resource("a"));
        let b = graph.add_resource(resource("b"));
        graph.add_pass(pass("p", &[b], &[a]));
        graph.add_pass(pass("q", &[a], &[b]));
        graph.outputs = vec![a];
        assert!(graph.compile().is_err());
    }

    #[test]
    fn invalid_resource_id_is_rejected() {
        let mut graph = RenderGraph::new();
        let out = graph.add_resource(resource("out"));
        graph.add_pass(pass("p", &[ResourceId(99)], &[out]));
        graph.outputs = vec![out];
        assert!(graph.compile().is_err());
    }

    #[test]
    fn diamond_keeps_both_branches() {
        let mut graph = RenderGraph::new();
        let src = graph.add_resource(resource("src"));
        let left = graph.add_resource(resource("left"));
        let right = graph.add_resource(resource("right"));
        let out = graph.add_resource(resource("out"));
        graph.add_pass(pass("split_l", &[src], &[left]));
        graph.add_pass(pass("split_r", &[src], &[right]));
        graph.add_pass(pass("merge", &[left, right], &[out]));
        graph.outputs = vec![out];
        let compiled = graph.compile().unwrap();
        assert_eq!(compiled.order.len(), 3);
        let merge_pos = compiled
            .order
            .iter()
            .position(|&i| graph.passes[i].name == "merge")
            .unwrap();
        assert_eq!(merge_pos, 2);
    }
}
