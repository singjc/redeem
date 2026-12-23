use candle_nn::VarMap;

pub fn param_count(varmap: &VarMap) -> usize {
    let data = varmap.data().lock().unwrap();
    data.values()
        .map(|tensor| tensor.shape().dims().iter().product::<usize>())
        .sum()
}

pub fn summary_detailed(varmap: &VarMap, arch: &str) -> String {
    let data = varmap.data().lock().unwrap();
    let mut entries: Vec<(String, Vec<usize>, usize)> = Vec::with_capacity(data.len());
    for (name, tensor) in data.iter() {
        let shape = tensor.shape().dims().to_vec();
        let numel: usize = shape.iter().product();
        entries.push((name.clone(), shape, numel));
    }
    let total: usize = entries.iter().map(|e| e.2).sum();
    use std::collections::HashMap;
    let mut groups: HashMap<String, (usize, usize)> = HashMap::new();
    for (name, _, numel) in &entries {
        let prefix = name.split('.').next().unwrap_or(name).to_string();
        let entry = groups.entry(prefix).or_insert((0, 0));
        entry.0 += 1;
        entry.1 += *numel;
    }
    let mut groups: Vec<_> = groups.into_iter().collect();
    groups.sort_by_key(|(_, (_, params))| std::cmp::Reverse(*params));
    entries.sort_by_key(|e| std::cmp::Reverse(e.2));
    let mut out = format!("{} total_params={} groups={}\n", arch, total, groups.len());
    out.push_str(&format!(
        "{:<24} {:>8} {:>12}\n",
        "component", "tensors", "params"
    ));
    for (name, (count, params)) in groups.iter().take(20) {
        out.push_str(&format!("{:<24} {:>8} {:>12}\n", name, count, params));
    }
    out.push_str("\nTop tensors:\n");
    for (name, shape, numel) in entries.iter().take(20) {
        out.push_str(&format!(
            "{:<40} {:<20} {:>12}\n",
            name,
            format!("{:?}", shape),
            numel
        ));
    }
    out
}

pub fn summary_pretty(varmap: &VarMap, arch: &str) -> String {
    let data = varmap.data().lock().unwrap();
    use std::collections::BTreeMap;
    #[derive(Default)]
    struct Node {
        children: BTreeMap<String, Node>,
        tensors: Vec<(String, Vec<usize>, usize)>,
    }
    let mut root = Node::default();
    for (name, tensor) in data.iter() {
        let parts: Vec<&str> = name.split('.').collect();
        let shape = tensor.shape().dims().to_vec();
        let numel: usize = shape.iter().product();
        let mut node = &mut root;
        for part in &parts[..parts.len().saturating_sub(1)] {
            node = node.children.entry((*part).to_string()).or_default();
        }
        node.tensors
            .push((parts.last().unwrap().to_string(), shape, numel));
    }
    fn fmt_tensor(name: &str, shape: &[usize]) -> String {
        if name.ends_with("weight") && shape.len() == 2 {
            return format!(
                "Linear(in_features={}, out_features={})",
                shape[1], shape[0]
            );
        }
        if name.ends_with("bias") && shape.len() == 1 {
            return format!("bias[{}]", shape[0]);
        }
        if name.contains("emb") && shape.len() == 2 {
            return format!("Embedding(num={}, dim={})", shape[0], shape[1]);
        }
        format!("{} {:?}", name, shape)
    }
    fn write_node(out: &mut String, node: &Node, indent: usize) {
        let pad = "  ".repeat(indent);
        let write_tensors = |out: &mut String, node: &Node, pad: &str| {
            for (name, shape, _) in &node.tensors {
                out.push_str(&format!("{}({}): {}\n", pad, name, fmt_tensor(name, shape)));
            }
        };
        write_tensors(out, node, &format!("{pad}  "));
        // Numeric children (layer stacks) collapse into `(a-b): n x <module>` ranges,
        // printed once from the first member.
        let mut numeric = BTreeMap::new();
        for (name, child) in &node.children {
            match name.parse::<usize>() {
                Ok(idx) => {
                    numeric.insert(idx, child);
                }
                Err(_) => {
                    out.push_str(&format!("{}  ({}):\n", pad, name));
                    write_node(out, child, indent + 2);
                }
            }
        }
        let keys: Vec<usize> = numeric.keys().copied().collect();
        let mut start = 0;
        while start < keys.len() {
            let mut end = start;
            while end + 1 < keys.len() && keys[end + 1] == keys[end] + 1 {
                end += 1;
            }
            let (a, b) = (keys[start], keys[end]);
            let rep = numeric[&a];
            out.push_str(&format!(
                "{}  ({}-{}): {} x <module>\n",
                pad,
                a,
                b,
                b - a + 1
            ));
            for (name, child) in &rep.children {
                out.push_str(&format!("{}    ({}):\n", pad, name));
                write_node(out, child, indent + 3);
            }
            write_tensors(out, rep, &format!("{pad}    "));
            start = end + 1;
        }
    }
    let mut out = format!("{}(\n", arch);
    write_node(&mut out, &root, 1);
    out.push_str(")\n");
    out
}
